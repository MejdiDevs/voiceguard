"""API FastAPI de VoiceGuard. Lancement : uvicorn voiceguard.api:app --app-dir backend"""
from __future__ import annotations
import time
import numpy as np
import torch
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .config import RACINE, charger_config, fixer_graines
from .erreurs import ErreurVoiceGuard
from .pretraitement import pretraiter
from .verification import Verificateur
from .antispoof import DetecteurSpoof
from .fusion import decider
from .stockage import Registre
from .visualisation import resume_visuel

cfg = charger_config()
fixer_graines(cfg["graine"])
torch.set_num_threads(4)

app = FastAPI(title="VoiceGuard", description="Vérification du locuteur et détection de voix synthétiques")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])

verif = Verificateur(cfg)
spoof = DetecteurSpoof(cfg)
registre = Registre(RACINE / cfg["stockage"]["fichier_empreintes"])

# Mesure de latence au démarrage (BNF1 : < 2 s pour 5 s d'audio sur CPU)
_t = time.perf_counter()
_x = (np.random.randn(80000) * 0.1).astype(np.float32)
verif.embedding(_x); spoof.proba_reelle(_x)
LATENCE_5S = round(time.perf_counter() - _t, 3)
print(f"[VoiceGuard] latence mesurée pour 5 s d'audio : {LATENCE_5S} s")


@app.exception_handler(ErreurVoiceGuard)
async def gerer_erreur(_, e: ErreurVoiceGuard):
    return JSONResponse(status_code=e.statut, content={"code": e.code, "message": e.message})


async def _lire(f: UploadFile) -> np.ndarray:
    return pretraiter(await f.read(), cfg)


@app.get("/api/etat")
def etat():
    return {"modele_antispoof_charge": spoof.charge, "latence_5s_s": LATENCE_5S,
            "seuil_locuteur": cfg["verification"]["seuil"], "seuil_spoof": cfg["antispoof"]["seuil"],
            "nb_locuteurs": len(registre.donnees)}


@app.get("/api/locuteurs")
def locuteurs():
    return registre.lister()


@app.delete("/api/locuteurs/{nom}")
def supprimer(nom: str):
    if not registre.supprimer(nom):
        raise ErreurVoiceGuard("Locuteur non enrôlé.", "inconnu", 404)
    return {"ok": True}


@app.post("/api/enroler")
async def enroler(nom: str = Form(...), fichiers: list[UploadFile] = File(...)):
    v = cfg["verification"]
    nom = nom.strip()
    if not nom:
        raise ErreurVoiceGuard("Indiquez un nom pour le locuteur.", "nom_vide")
    if len(fichiers) < v["nb_min_enrolement"]:
        raise ErreurVoiceGuard(f"{v['nb_min_enrolement']} enregistrements minimum sont nécessaires "
                               f"(reçus : {len(fichiers)}).", "pas_assez")
    if len(fichiers) > v["nb_max_enrolement"]:
        raise ErreurVoiceGuard(f"{v['nb_max_enrolement']} enregistrements maximum.", "trop_de_fichiers")
    embs = [verif.embedding(await _lire(f)) for f in fichiers]
    # Cohérence : les enregistrements doivent venir de la même personne
    emp = verif.empreinte(embs)
    coh = [verif.cosinus(e, emp) for e in embs]
    paires = [verif.cosinus(a, b) for i, a in enumerate(embs) for b in embs[i + 1:]]
    if min(paires) < 0.4:
        raise ErreurVoiceGuard("Les enregistrements ne semblent pas provenir de la même personne.",
                               "incoherent")
    registre.enregistrer(nom, emp, len(embs))
    return {"nom": nom, "n": len(embs), "coherence": [round(c, 3) for c in coh]}


@app.post("/api/verifier")
async def verifier(nom: str = Form(...), fichier: UploadFile = File(...)):
    t0 = time.perf_counter()
    emp = registre.obtenir(nom)
    if emp is None:
        raise ErreurVoiceGuard(f"Le locuteur « {nom} » n'est pas enrôlé.", "non_enrole", 404)
    brut = await fichier.read()
    x = pretraiter(brut, cfg)
    cos = verif.cosinus(verif.embedding(x), emp)
    p = spoof.proba_reelle(x)
    d = decider(cos, p, cfg["verification"]["seuil"], cfg["antispoof"]["seuil"])
    return {**d, "cosinus": round(cos, 4), "p_reelle": round(p, 4),
            "seuil_locuteur": cfg["verification"]["seuil"], "seuil_spoof": cfg["antispoof"]["seuil"],
            "duree_parole_s": round(len(x) / 16000, 2),
            "latence_s": round(time.perf_counter() - t0, 3),
            "modele_antispoof_charge": spoof.charge,
            "visuel": resume_visuel(x)}


@app.post("/api/identifier")
async def identifier(fichier: UploadFile = File(...)):
    """Mode 1 contre N (BF7) : ensemble ouvert, renvoie « inconnu » sous le seuil."""
    if not registre.donnees:
        raise ErreurVoiceGuard("Aucun locuteur enrôlé.", "registre_vide", 404)
    x = pretraiter(await fichier.read(), cfg)
    e = verif.embedding(x)
    classement = sorted(((n, verif.cosinus(e, emp)) for n, emp in registre.tous().items()),
                        key=lambda t: -t[1])
    seuil = cfg["verification"]["seuil"]
    p = spoof.proba_reelle(x)
    meilleur, score = classement[0]
    return {"identifie": meilleur if score >= seuil else None, "meilleur": meilleur,
            "classement": [{"nom": n, "cosinus": round(c, 4)} for n, c in classement],
            "p_reelle": round(p, 4), "voix_ok": p >= cfg["antispoof"]["seuil"],
            "seuil_locuteur": seuil, "visuel": resume_visuel(x)}


@app.get("/api/resultats")
def resultats():
    """Résultats d'évaluation produits par scripts/evaluer.py (EER, courbes DET, attaques)."""
    import json
    f = RACINE / "resultats" / "resultats.json"
    if not f.exists():
        raise ErreurVoiceGuard("Aucun résultat d'évaluation : lancez « python scripts/evaluer.py ».",
                               "pas_de_resultats", 404)
    return json.loads(f.read_text(encoding="utf-8"))
