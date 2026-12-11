"""Entraîne le LCNN (LFCC + activation MFM) sur ASVspoof 2019 LA (train), sélection sur l'EER de dev.

Usage : python scripts/entrainer_lcnn.py [--epoques 30] [--batch 64]
Prérequis : scripts/preparer_la.py. Sortie : models/lcnn.pt, resultats/entrainement_lcnn.json
Durée indicative : < 1 h sur RTX 3050 (BNF3 : < 2 h sur Colab T4).
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
import torch.nn.functional as F

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "backend"))
from voiceguard.config import charger_config, fixer_graines
from voiceguard.lfcc import LFCC, ajuster_trames
from voiceguard.lcnn import LCNN
from voiceguard.metriques import eer

PAS = 160


class Jeu:
    """Accès aux signaux concaténés (npz) avec découpe aléatoire de ~4 s et augmentations."""

    def __init__(self, nom, trames, augmente):
        d = np.load(RACINE / f"data/processed/la_{nom}.npz")
        self.audio, self.long, self.y = d["audio"], d["longueurs"], d["y"]
        self.deb = np.r_[0, np.cumsum(self.long)[:-1]]
        self.n, self.taille, self.augmente = len(self.y), trames * PAS, augmente

    def exemple(self, i, rng):
        x = self.audio[self.deb[i]: self.deb[i] + self.long[i]].astype(np.float32)
        if len(x) < self.taille:
            x = np.tile(x, int(np.ceil(self.taille / max(len(x), 1))))
        d = rng.integers(0, len(x) - self.taille + 1) if self.augmente else (len(x) - self.taille) // 2
        x = x[d: d + self.taille]
        if self.augmente:
            x = x * 10 ** (rng.uniform(-6, 6) / 20)                         # gain
            if rng.random() < 0.6:                                          # bruit blanc, SNR 15–30 dB
                snr = rng.uniform(15, 30)
                x = x + rng.standard_normal(len(x)).astype(np.float32) * np.sqrt(np.mean(x**2) / 10 ** (snr / 10))
        return x, self.y[i]


def lot(jeu, idx, rng, lfcc, dev):
    xs, ys = zip(*(jeu.exemple(i, rng) for i in idx))
    x = torch.from_numpy(np.stack(xs)).to(dev)
    f = lfcc(x)[..., : jeu.taille // PAS]
    f = (f - f.mean(-1, keepdim=True)) / (f.std(-1, keepdim=True) + 1e-5)   # normalisation par fenêtre
    return f.unsqueeze(1), torch.tensor(ys, device=dev)


@torch.no_grad()
def scores(model, jeu, lfcc, dev, batch=128):
    model.eval(); rng = np.random.default_rng(0); out = []
    for d in range(0, jeu.n, batch):
        f, _ = lot(jeu, range(d, min(d + batch, jeu.n)), rng, lfcc, dev)
        out.append(F.softmax(model(f), -1)[:, 1].cpu().numpy())
    s = np.concatenate(out)
    return s[jeu.y == 1], s[jeu.y == 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epoques", type=int, default=30); ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--patience", type=int, default=6)
    a = ap.parse_args()
    cfg = charger_config(); fixer_graines(cfg["graine"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    lf = cfg["antispoof"]["lfcc"]; T = cfg["antispoof"]["trames"]
    lfcc = LFCC(16000, lf["n_fft"], lf["fenetre"], lf["pas"], lf["n_filtres"], lf["n_coeffs"]).to(dev)
    train, dev_set = Jeu("train", T, True), Jeu("dev", T, False)
    model = LCNN().to(dev)
    # Pondération des classes : LA train ≈ 1 bona fide pour 9 spoof
    n1 = int(train.y.sum()); n0 = train.n - n1
    poids = torch.tensor([train.n / (2 * n0), train.n / (2 * n1)], dtype=torch.float32, device=dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-4)
    pas_par_epoque = train.n // a.batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epoques * pas_par_epoque)
    rng = np.random.default_rng(cfg["graine"]); meilleur, sans_progres, histo = 1.0, 0, []
    print(f"Entraînement sur {dev} : {train.n} fichiers, bona fide {n1}, spoof {n0}, poids {poids.tolist()}")
    for ep in range(1, a.epoques + 1):
        model.train(); perm = rng.permutation(train.n); t0 = time.time(); perte = 0.0
        for k in range(pas_par_epoque):
            f, y = lot(train, perm[k * a.batch:(k + 1) * a.batch], rng, lfcc, dev)
            l = F.cross_entropy(model(f), y, weight=poids)
            opt.zero_grad(); l.backward(); opt.step(); sched.step(); perte += l.item()
        sb, ss = scores(model, dev_set, lfcc, dev)
        e, _ = eer(sb, ss)
        histo.append({"epoque": ep, "perte": perte / pas_par_epoque, "eer_dev": e})
        print(f"époque {ep:2d} | perte {perte/pas_par_epoque:.4f} | EER dev {e*100:5.2f} % | {time.time()-t0:.0f} s")
        if e < meilleur:
            meilleur, sans_progres = e, 0
            (RACINE / "models").mkdir(exist_ok=True)
            torch.save(model.state_dict(), RACINE / cfg["antispoof"]["poids"])
        else:
            sans_progres += 1
            if sans_progres >= a.patience:
                print("Arrêt anticipé."); break
    (RACINE / "resultats").mkdir(exist_ok=True)
    (RACINE / "resultats/entrainement_lcnn.json").write_text(json.dumps({"meilleur_eer_dev": meilleur, "historique": histo}))
    print(f"Meilleur EER dev : {meilleur*100:.2f} % → {cfg['antispoof']['poids']}")


if __name__ == "__main__":
    main()
