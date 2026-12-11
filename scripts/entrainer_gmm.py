"""Baseline anti-spoofing : LFCC (60 dim) + deux GMM (bona fide / spoof), score = rapport de log-vraisemblance.

Usage : python scripts/entrainer_gmm.py [--composantes 256]  → models/gmm_bonafide.pkl, models/gmm_spoof.pkl
"""
import argparse, pickle, sys
from pathlib import Path
import numpy as np
import torch
from sklearn.mixture import GaussianMixture

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "backend"))
from voiceguard.config import charger_config, fixer_graines
from voiceguard.lfcc import LFCC


def trames_lfcc(audio, longueurs, y, classe, lfcc, max_trames, rng):
    deb = np.r_[0, np.cumsum(longueurs)[:-1]]
    idx = rng.permutation(np.flatnonzero(y == classe))
    out, total = [], 0
    for i in idx:
        x = torch.from_numpy(audio[deb[i]: deb[i] + longueurs[i]].astype(np.float32))[None]
        f = lfcc(x)[0].T.numpy()                      # [T, 60]
        out.append(f); total += len(f)
        if total >= max_trames:
            break
    return np.concatenate(out)[:max_trames]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--composantes", type=int, default=256)
    ap.add_argument("--max-trames", type=int, default=600000)
    a = ap.parse_args()
    cfg = charger_config(); fixer_graines(cfg["graine"]); rng = np.random.default_rng(cfg["graine"])
    lf = cfg["antispoof"]["lfcc"]
    lfcc = LFCC(16000, lf["n_fft"], lf["fenetre"], lf["pas"], lf["n_filtres"], lf["n_coeffs"])
    d = np.load(RACINE / "data/processed/la_train.npz")
    for nom, classe in [("bonafide", 1), ("spoof", 0)]:
        X = trames_lfcc(d["audio"], d["longueurs"], d["y"], classe, lfcc, a.max_trames, rng)
        print(f"{nom}: {len(X)} trames → GMM {a.composantes} composantes")
        g = GaussianMixture(a.composantes, covariance_type="diag", max_iter=20, random_state=cfg["graine"], verbose=1).fit(X)
        pickle.dump(g, open(RACINE / f"models/gmm_{nom}.pkl", "wb"))
    print("GMM enregistrés dans models/")


if __name__ == "__main__":
    main()
