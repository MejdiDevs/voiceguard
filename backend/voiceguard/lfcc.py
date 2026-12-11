"""Caractéristiques LFCC (bancs de filtres linéaires) + deltas : 60 dimensions par trame."""
import numpy as np
import torch
import torchaudio


class LFCC(torch.nn.Module):
    def __init__(self, frequence=16000, n_fft=512, fenetre=400, pas=160, n_filtres=60, n_coeffs=20):
        super().__init__()
        # torchaudio calcule des LFCC : spectrogramme de puissance → filtres linéaires → log → DCT
        self.lfcc = torchaudio.transforms.LFCC(
            sample_rate=frequence, n_filter=n_filtres, n_lfcc=n_coeffs, f_min=0.0, f_max=None,
            speckwargs={"n_fft": n_fft, "win_length": fenetre, "hop_length": pas, "center": True})
        self.delta = torchaudio.transforms.ComputeDeltas(win_length=5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : [B, N] → [B, 60, T] (statique + Δ + ΔΔ)."""
        c = self.lfcc(x)
        d1 = self.delta(c)
        d2 = self.delta(d1)
        return torch.cat([c, d1, d2], dim=1)


def ajuster_trames(f: torch.Tensor, trames: int) -> torch.Tensor:
    """Recadre ou répète la séquence pour obtenir exactement `trames` trames (axe temps = -1)."""
    t = f.shape[-1]
    if t >= trames:
        debut = (t - trames) // 2
        return f[..., debut: debut + trames]
    reps = int(np.ceil(trames / t))
    return f.repeat(*([1] * (f.dim() - 1)), reps)[..., :trames]
