"""Expérience 3 + agrégation : écrit resultats/resultats.json lu par l'interface (page Évaluation).

Expérience 3 — système complet : taux d'acceptation des attaques sans / avec le module anti-spoofing.
Essais construits à partir des protocoles ASV de LA (eval) : cibles, non-cibles, spoofs ; score ASV = cosinus ECAPA
avec l'empreinte moyenne des enregistrements d'enrôlement du locuteur ; score anti-spoofing = LCNN.

Usage : python scripts/evaluer.py [--max-essais 6000]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import soundfile as sf

sys.stdout.reconfigure(line_buffering=True)
RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "backend"))
from voiceguard.config import charger_config, fixer_graines
from voiceguard.donnees_la import trouver_la
from voiceguard.pretraitement import pretraiter
from voiceguard.verification import Verificateur
from voiceguard.metriques import eer


def lire_protocoles_asv(la: Path):
    """Retourne (enrôlements {spk: [fichiers]}, essais [(spk, fichier, type)]) pour eval, types : target/nontarget/spoof."""
    rep = la / "ASVspoof2019_LA_asv_protocols"
    enr_f = [p for p in rep.glob("*") if "eval" in p.name and p.name.endswith(".trn.txt")]
    essais_f = [p for p in rep.glob("*") if ".eval.gi." in p.name and p.name.endswith(".trl.txt")]  # tous genres confondus
    if not enr_f or not essais_f:
        raise FileNotFoundError(f"Protocoles ASV d'évaluation introuvables dans {rep}: {[p.name for p in rep.glob('*')]}")
    enr = {}
    for p in enr_f:
        for l in p.read_text().splitlines():
            spk, fichiers = l.split()
            enr[spk] = fichiers.split(",")
    essais = []
    for p in essais_f:
        for l in p.read_text().splitlines():
            c = l.split()                      # « LA_0027 LA_E_9185691 bonafide target »
            essais.append((c[0], c[1], c[-1]))
    return enr, essais


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--max-essais", type=int, default=6000)
    a = ap.parse_args()
    cfg = charger_config(); fixer_graines(cfg["graine"]); rng = np.random.default_rng(cfg["graine"])
    la = trouver_la(RACINE)
    sc = np.load(RACINE / "resultats/scores_antispoof_eval.npz")        # produit par evaluer_antispoof.py
    p_reelle = dict(zip(sc["fichier"], sc["lcnn_adapte"]))     # modèle réellement servi par l'application
    enr, essais = lire_protocoles_asv(la)
    par_type = {t: [e for e in essais if e[2] == t] for t in ("target", "nontarget", "spoof")}
    sel = []
    for t, l in par_type.items():
        idx = rng.permutation(len(l))[: a.max_essais // 3]
        sel += [l[i] for i in idx]
    manquants = [e[1] for e in sel if e[1] not in p_reelle]
    assert not manquants, f"{len(manquants)} essais sans score anti-spoofing (ex. {manquants[:3]})"
    v = Verificateur(cfg, device="cuda")
    dossier = la / "ASVspoof2019_LA_eval" / "flac"

    def emb(f):
        x, _ = sf.read(dossier / f"{f}.flac", dtype="float32")
        return v.embedding(pretraiter(x, cfg, strict=False))

    empreintes = {}
    for spk in {e[0] for e in sel}:
        empreintes[spk] = v.empreinte([emb(f) for f in enr[spk]])
    cos = {"target": [], "nontarget": [], "spoof": []}; pr = {"target": [], "nontarget": [], "spoof": []}
    for spk, f, t in sel:
        cos[t].append(float(v.cosinus(emb(f), empreintes[spk]))); pr[t].append(p_reelle[f])
    cos = {k: np.array(x) for k, x in cos.items()}; pr = {k: np.array(x) for k, x in pr.items()}

    e_asv, th = eer(cos["target"], np.r_[cos["nontarget"], cos["spoof"]])
    th_a = cfg["verification"]["seuil"]; th_b = cfg["antispoof"]["seuil"]
    sans = float((cos["spoof"] >= th_a).mean())
    avec = float(((cos["spoof"] >= th_a) & (pr["spoof"] >= th_b)).mean())
    faux_rejets_avec = float(1 - ((cos["target"] >= th_a) & (pr["target"] >= th_b)).mean())
    faux_rejets_sans = float(1 - (cos["target"] >= th_a).mean())
    print(f"Attaques acceptées : {sans*100:.1f} % sans détecteur → {avec*100:.1f} % avec détecteur")
    print(f"Cibles rejetées à tort : {faux_rejets_sans*100:.1f} % → {faux_rejets_avec*100:.1f} %")

    # agrégation pour l'interface
    ver = json.loads((RACINE / "resultats/verification.json").read_text())
    spf = json.loads((RACINE / "resultats/antispoof.json").read_text())
    modules = [{"nom": "Vérification · ECAPA-TDNN", "jeu": ver["jeu"], "eer": ver["eer"], "cible": "< 3 %", "cible_atteinte": ver["eer"] < 0.03}]
    det = [{"nom": "ECAPA-TDNN (LibriSpeech)", **ver["det"]}]
    for nom, s in spf["systemes"].items():
        modules.append({"nom": f"Anti-spoofing · {nom}", "jeu": spf["jeu"], "eer": s["eer"], "cible": "< 10 %", "cible_atteinte": s["eer"] < 0.10})
        det.append({"nom": nom, **s["det"]})
    (RACINE / "resultats/resultats.json").write_text(json.dumps({
        "modules": modules, "det": det,
        "attaques": [{"nom": "Voix synthétiques (LA eval, A07–A19)", "sans": sans, "avec": avec}],
        "faux_rejets": {"sans": faux_rejets_sans, "avec": faux_rejets_avec}, "nb_essais": int(len(sel)),
        "par_attaque_lcnn": spf["systemes"]["LFCC + LCNN"]["par_attaque"],
        "par_attaque_gmm": spf["systemes"]["LFCC + GMM"]["par_attaque"]}, ensure_ascii=False), encoding="utf-8")
    print("→ resultats/resultats.json")


if __name__ == "__main__":
    main()
