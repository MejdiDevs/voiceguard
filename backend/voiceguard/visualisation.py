"""Données pour l'affichage : forme d'onde réduite et spectrogramme log-Mel (BF8)."""
import numpy as np
import torch
import torchaudio

_mel = torchaudio.transforms.MelSpectrogram(16000, n_fft=512, hop_length=160, n_mels=64, f_max=8000)


def resume_visuel(x: np.ndarray, points: int = 400, colonnes: int = 200) -> dict:
    # forme d'onde : amplitude max par segment
    seg = np.array_split(np.abs(x), points)
    onde = [round(float(s.max()), 3) for s in seg if len(s)]
    m = 10 * torch.log10(_mel(torch.from_numpy(x).float()) + 1e-8)
    m = torch.nn.functional.adaptive_avg_pool1d(m.unsqueeze(0), colonnes).squeeze(0)
    m = ((m - m.max() + 80).clamp(min=0) / 80 * 255).byte().numpy()   # 0..255, dynamique de 80 dB
    return {"onde": onde, "spectrogramme": m.tolist()}
