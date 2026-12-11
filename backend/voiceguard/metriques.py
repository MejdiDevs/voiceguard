"""Métriques d'évaluation : EER, minDCF, points de courbes ROC/DET (BF9)."""
import numpy as np
from sklearn.metrics import roc_curve


def courbe_far_frr(scores_cible: np.ndarray, scores_non_cible: np.ndarray):
    """Retourne (seuils, FAR, FRR). Un score élevé = « cible » (accepté)."""
    y = np.r_[np.ones(len(scores_cible)), np.zeros(len(scores_non_cible))]
    s = np.r_[scores_cible, scores_non_cible]
    far, tpr, seuils = roc_curve(y, s)
    return seuils, far, 1 - tpr


def eer(scores_cible, scores_non_cible) -> tuple[float, float]:
    """Taux d'égale erreur et seuil associé (interpolation linéaire au croisement FAR = FRR)."""
    seuils, far, frr = courbe_far_frr(np.asarray(scores_cible), np.asarray(scores_non_cible))
    i = int(np.nanargmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2), float(seuils[i])


def min_dcf(scores_cible, scores_non_cible, p_cible=0.01, c_miss=1.0, c_fa=1.0) -> float:
    _, far, frr = courbe_far_frr(np.asarray(scores_cible), np.asarray(scores_non_cible))
    dcf = c_miss * frr * p_cible + c_fa * far * (1 - p_cible)
    return float(dcf.min() / min(c_miss * p_cible, c_fa * (1 - p_cible)))


def points_det(scores_cible, scores_non_cible, n=200) -> dict:
    """Sous-échantillonne la courbe pour l'affichage (valeurs bornées pour l'échelle probit)."""
    _, far, frr = courbe_far_frr(np.asarray(scores_cible), np.asarray(scores_non_cible))
    idx = np.unique(np.linspace(0, len(far) - 1, n).astype(int))
    far, frr = np.clip(far[idx], 0.001, 0.999), np.clip(frr[idx], 0.001, 0.999)
    return {"far": [round(float(v), 5) for v in far], "frr": [round(float(v), 5) for v in frr]}
