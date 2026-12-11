"""Module B — Détection de voix synthétique : LFCC → LCNN → P(voix réelle)."""
from __future__ import annotations
import numpy as np
import torch
from .config import RACINE
from .lfcc import LFCC, ajuster_trames
from .lcnn import LCNN


class DetecteurSpoof:
    def __init__(self, cfg: dict, device: str = "cpu"):
        a = cfg["antispoof"]
        self.device, self.trames = device, a["trames"]
        lf = a["lfcc"]
        self.lfcc = LFCC(cfg["audio"]["frequence"], lf["n_fft"], lf["fenetre"], lf["pas"],
                         lf["n_filtres"], lf["n_coeffs"]).to(device)
        self.reseau = LCNN().to(device).eval()
        chemin = RACINE / a["poids"]
        self.charge = chemin.exists()
        if self.charge:
            self.reseau.load_state_dict(torch.load(chemin, map_location=device))

    @torch.no_grad()
    def proba_reelle(self, x: np.ndarray) -> float:
        """Moyenne de P(réelle) sur des fenêtres de ~4 s couvrant tout l'enregistrement."""
        t = torch.from_numpy(x).float().unsqueeze(0).to(self.device)
        f = self.lfcc(t)                                   # [1, 60, T]
        n = f.shape[-1]
        pas = self.trames
        fenetres = [ajuster_trames(f[..., d:d + pas], pas) for d in range(0, max(n - pas // 2, 1), pas)]
        batch = torch.stack(fenetres, 0)                   # [W, 1, 60, trames]
        # normalisation par fenêtre, identique à l'entraînement
        batch = (batch - batch.mean(-1, keepdim=True)) / (batch.std(-1, keepdim=True) + 1e-5)
        p = torch.softmax(self.reseau(batch), dim=-1)[:, 1]
        return float(p.mean())
