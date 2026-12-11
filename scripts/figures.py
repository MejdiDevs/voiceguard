"""Figures du rapport (BF9) : courbes DET et ROC, histogrammes de scores, EER par attaque. → resultats/figures/*.png

Usage : python scripts/figures.py   (après make verification, make antispoof, make systeme)
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

RACINE = Path(__file__).resolve().parents[1]
SORTIE = RACINE / "resultats/figures"; SORTIE.mkdir(parents=True, exist_ok=True)
ENCRE, SIGNAL, VERT, GRIS = "#15130f", "#ff5a1f", "#1d6a47", "#8c8676"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": ENCRE, "figure.dpi": 150, "axes.titleweight": "bold"})


def courbes():
    res = json.loads((RACINE / "resultats/resultats.json").read_text())
    couleurs = [ENCRE, SIGNAL, VERT, GRIS]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    ticks = np.array([0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4])
    for i, c in enumerate(res["det"]):
        far, frr = np.array(c["far"]), np.array(c["frr"])
        ax[0].plot(norm.ppf(far), norm.ppf(frr), color=couleurs[i % 4], lw=2, label=c["nom"])
        ax[1].plot(far, 1 - frr, color=couleurs[i % 4], lw=2, label=c["nom"])
    ax[0].plot([-3, 0], [-3, 0], "--", color=GRIS, lw=1)
    ax[0].set_xticks(norm.ppf(ticks)); ax[0].set_xticklabels([f"{t*100:g}" for t in ticks])
    ax[0].set_yticks(norm.ppf(ticks)); ax[0].set_yticklabels([f"{t*100:g}" for t in ticks])
    ax[0].set(xlim=(norm.ppf(0.004), norm.ppf(0.5)), ylim=(norm.ppf(0.004), norm.ppf(0.5)),
              xlabel="Fausses acceptations (%)", ylabel="Faux rejets (%)", title="Courbes DET")
    ax[1].plot([0, 1], [0, 1], "--", color=GRIS, lw=1)
    ax[1].set(xlabel="Taux de fausses acceptations", ylabel="Taux de vrais positifs", title="Courbes ROC")
    ax[0].legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(SORTIE / "det_roc.png"); plt.close(fig)


def histogrammes():
    f = RACINE / "resultats/scores_antispoof_eval.npz"
    if not f.exists(): return
    d = np.load(f); y = d["y"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for a, (nom, s) in zip(ax, [("LFCC + GMM (rapport de log-vraisemblance)", d["gmm"]), ("LFCC + LCNN (P voix réelle)", d["lcnn"])]):
        b = np.linspace(np.percentile(s, 0.5), np.percentile(s, 99.5), 60)
        a.hist(s[y == 1], b, alpha=.7, color=VERT, label="voix réelles"); a.hist(s[y == 0], b, alpha=.7, color=SIGNAL, label="attaques")
        a.set(title=nom, xlabel="score"); a.set_yscale("log")
    ax[0].set_ylabel("fichiers (échelle log)"); ax[0].legend(frameon=False); fig.tight_layout(); fig.savefig(SORTIE / "histogrammes_scores.png"); plt.close(fig)


def par_attaque():
    res = json.loads((RACINE / "resultats/antispoof.json").read_text())
    fig, ax = plt.subplots(figsize=(10, 3.8)); w = 0.8 / len(res["systemes"])
    cols = [GRIS, SIGNAL, VERT]
    for k, (nom, s) in enumerate(res["systemes"].items()):
        att = list(s["par_attaque"]); ax.bar(np.arange(len(att)) + k * w, [s["par_attaque"][a] * 100 for a in att], w, label=f"{nom} (EER global {s['eer']*100:.1f} %)", color=cols[k % 3])
    ax.set_xticks(np.arange(len(att)) + w * (len(res["systemes"]) - 1) / 2); ax.set_xticklabels(att)
    ax.set(ylabel="EER (%)", title="Généralisation : EER par algorithme d'attaque (A07–A19 jamais vus à l'entraînement, sauf A16 = A04 et A19 = A06)")
    ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(SORTIE / "eer_par_attaque.png"); plt.close(fig)


if __name__ == "__main__":
    courbes(); histogrammes(); par_attaque(); print("Figures écrites dans resultats/figures/")
