"""Pré-traite ASVspoof 2019 LA : décodage, normalisation RMS, SUPPRESSION DES SILENCES (même fonction qu'en inférence).

Pourquoi : dans LA, la durée des silences est corrélée à l'étiquette (Müller et al., 2021). Sans ce
nettoyage, le réseau apprend le silence et non la voix. Résultat : un fichier .npy par partie (float16).
Usage : python scripts/preparer_la.py [train dev eval]
"""
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import soundfile as sf
from tqdm import tqdm

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "backend"))
from voiceguard.config import charger_config
from voiceguard.donnees_la import trouver_la, lire_cm
from voiceguard.pretraitement import pretraiter

CFG = charger_config()


def traiter(chemin):
    x, _ = sf.read(chemin, dtype="float32")
    try:
        return pretraiter(x, CFG, strict=False).astype(np.float16)
    except Exception:
        return x[:16000].astype(np.float16)


def main(parties):
    la = trouver_la(RACINE)
    sortie = RACINE / "data/processed"; sortie.mkdir(parents=True, exist_ok=True)
    for partie in parties:
        items = lire_cm(la, partie)
        with Pool() as p:
            audios = list(tqdm(p.imap(traiter, [i[0] for i in items], chunksize=64), total=len(items), desc=partie))
        longueurs = np.array([len(a) for a in audios])
        np.savez(sortie / f"la_{partie}.npz", audio=np.concatenate(audios), longueurs=longueurs,
                 y=np.array([i[1] for i in items]), attaque=np.array([i[2] for i in items]),
                 spk=np.array([i[3] for i in items]), fichier=np.array([i[0].stem for i in items]))
        print(f"{partie}: {len(items)} fichiers, durée utile moyenne {longueurs.mean()/16000:.2f} s, "
              f"bona fide {np.mean([i[1] for i in items])*100:.1f} %")


if __name__ == "__main__":
    main(sys.argv[1:] or ["train", "dev", "eval"])
