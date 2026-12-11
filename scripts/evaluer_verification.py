"""Expérience 1 — Vérification seule sur LibriSpeech test-clean : EER, seuil, courbe DET.

Usage : python scripts/evaluer_verification.py [--max-locuteurs 40] [--par-locuteur 12]
Écrit resultats/verification.json et propose le seuil à copier dans config.yaml.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import soundfile as sf
from tqdm import tqdm

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "backend"))
from voiceguard.config import charger_config, fixer_graines
from voiceguard.pretraitement import pretraiter
from voiceguard.verification import Verificateur
from voiceguard.metriques import eer, min_dcf, points_det


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-locuteurs", type=int, default=40)
    ap.add_argument("--par-locuteur", type=int, default=12, help="enregistrements par locuteur")
    ap.add_argument("--essais", type=int, default=30000, help="nombre d'essais non-cibles tirés")
    a = ap.parse_args()
    cfg = charger_config(); fixer_graines(cfg["graine"])
    rng = np.random.default_rng(cfg["graine"])

    racine = RACINE / "data/raw/LibriSpeech/test-clean"
    locuteurs = sorted(p for p in racine.iterdir() if p.is_dir())[: a.max_locuteurs]
    v = Verificateur(cfg, device="cuda")

    embs, etiq = [], []
    for loc in tqdm(locuteurs, desc="Embeddings"):
        fichiers = sorted(loc.rglob("*.flac"))
        choix = rng.choice(len(fichiers), min(a.par_locuteur, len(fichiers)), replace=False)
        for i in choix:
            x, sr = sf.read(fichiers[i], dtype="float32")
            y = pretraiter(x, cfg, strict=False)
            if len(y) < 16000:          # moins d'1 s de parole utile : écarté (comme l'interface le refuserait)
                continue
            embs.append(v.embedding(y)); etiq.append(loc.name)
    E, L = np.stack(embs), np.array(etiq)
    S = E @ E.T                                                  # cosinus (embeddings normalisés)
    iu = np.triu_indices(len(E), k=1)
    meme = (L[:, None] == L[None, :])[iu]
    cibles, non_cibles = S[iu][meme], S[iu][~meme]
    non_cibles = rng.choice(non_cibles, min(a.essais, len(non_cibles)), replace=False)

    e, seuil = eer(cibles, non_cibles)
    res = {"jeu": "LibriSpeech test-clean", "locuteurs": len(locuteurs), "essais_cibles": int(len(cibles)),
           "essais_non_cibles": int(len(non_cibles)), "eer": e, "seuil_eer": seuil,
           "min_dcf": min_dcf(cibles, non_cibles), "det": points_det(cibles, non_cibles),
           "scores_cibles_moy": float(cibles.mean()), "scores_non_cibles_moy": float(non_cibles.mean())}
    (RACINE / "resultats").mkdir(exist_ok=True)
    (RACINE / "resultats/verification.json").write_text(json.dumps(res), encoding="utf-8")
    print(f"\nEER = {e*100:.2f} %  |  seuil EER = {seuil:.3f}  |  minDCF = {res['min_dcf']:.3f}")
    print(f"→ mettre verification.seuil: {seuil:.2f} dans config.yaml")


if __name__ == "__main__":
    main()
