"""Expérience 2 — Anti-spoofing sur ASVspoof 2019 LA (eval) : GMM de base vs LCNN, EER global et par attaque.

Usage : python scripts/evaluer_antispoof.py  → resultats/antispoof.json
"""
import json, pickle, sys
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F

sys.stdout.reconfigure(line_buffering=True)
RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "backend"))
from voiceguard.config import charger_config
from voiceguard.lfcc import LFCC, ajuster_trames
from voiceguard.lcnn import LCNN
from voiceguard.metriques import eer, points_det


def main():
    cfg = charger_config(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    lf = cfg["antispoof"]["lfcc"]; T = cfg["antispoof"]["trames"]
    lfcc = LFCC(16000, lf["n_fft"], lf["fenetre"], lf["pas"], lf["n_filtres"], lf["n_coeffs"]).to(dev)
    d = np.load(RACINE / "data/processed/la_eval.npz")
    audio, long_, y, att = d["audio"], d["longueurs"], d["y"], d["attaque"]
    deb = np.r_[0, np.cumsum(long_)[:-1]]
    # Le modèle de l'expérience 2 est celui entraîné sur LA seul (lcnn_la.pt) ; à défaut, lcnn.pt
    poids = RACINE / "models/lcnn_la.pt"
    poids = poids if poids.exists() else RACINE / cfg["antispoof"]["poids"]
    net = LCNN().to(dev).eval(); net.load_state_dict(torch.load(poids, map_location=dev))
    gb = pickle.load(open(RACINE / "models/gmm_bonafide.pkl", "rb")); gs = pickle.load(open(RACINE / "models/gmm_spoof.pkl", "rb"))

    # Modèle adapté (servi par l'application) s'il diffère du modèle LA seul
    app = RACINE / cfg["antispoof"]["poids"]
    net_app = None
    if app.exists() and (RACINE / "models/lcnn_la.pt").exists() and app.read_bytes() != (RACINE / "models/lcnn_la.pt").read_bytes():
        net_app = LCNN().to(dev).eval(); net_app.load_state_dict(torch.load(app, map_location=dev))
    s_lcnn, s_gmm, s_app = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
    with torch.no_grad():
        for i in range(len(y)):
            x = torch.from_numpy(audio[deb[i]: deb[i] + long_[i]].astype(np.float32))[None].to(dev)
            f = lfcc(x)                                                       # [1, 60, T']
            s_gmm[i] = float(np.mean(gb.score_samples(f[0].T.cpu().numpy()) - gs.score_samples(f[0].T.cpu().numpy())))
            fen = [ajuster_trames(f[..., k:k + T], T) for k in range(0, max(f.shape[-1] - T // 2, 1), T)]
            b = torch.stack(fen, 0); b = (b - b.mean(-1, keepdim=True)) / (b.std(-1, keepdim=True) + 1e-5)
            s_lcnn[i] = float(F.softmax(net(b), -1)[:, 1].mean())
            if net_app is not None:
                s_app[i] = float(F.softmax(net_app(b), -1)[:, 1].mean())

    res = {"jeu": "ASVspoof 2019 LA eval", "systemes": {}}
    systemes = [("LFCC + GMM", s_gmm), ("LFCC + LCNN", s_lcnn)] + ([("LFCC + LCNN adapté", s_app)] if net_app is not None else [])
    for nom, s in systemes:
        e, seuil = eer(s[y == 1], s[y == 0])
        par_attaque = {}
        for a in sorted(set(att) - {"bona fide"}):
            m = (att == a)
            par_attaque[a] = eer(s[y == 1], s[m])[0]
        res["systemes"][nom] = {"eer": e, "seuil": seuil, "par_attaque": par_attaque,
                                "det": points_det(s[y == 1], s[y == 0])}
        print(f"{nom:14s} EER = {e*100:5.2f} %   " + " ".join(f"{a}:{v*100:.1f}" for a, v in par_attaque.items()))
    np.savez(RACINE / "resultats/scores_antispoof_eval.npz", gmm=s_gmm, lcnn=s_lcnn, lcnn_adapte=s_app if net_app is not None else s_lcnn, y=y, attaque=att, fichier=d["fichier"])
    (RACINE / "resultats/antispoof.json").write_text(json.dumps(res), encoding="utf-8")


if __name__ == "__main__":
    main()
