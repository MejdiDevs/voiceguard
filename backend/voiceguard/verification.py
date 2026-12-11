"""Module A — Vérification du locuteur (ECAPA-TDNN pré-entraîné SpeechBrain)."""
from __future__ import annotations
import numpy as np
import torch
from .config import RACINE


class Verificateur:
    """Extrait un embedding de 192 dimensions et le compare par similarité cosinus."""

    def __init__(self, cfg: dict, device: str = "cpu"):
        from speechbrain.inference.speaker import EncoderClassifier
        v = cfg["verification"]
        self.device = device
        self.modele = EncoderClassifier.from_hparams(
            source=v["modele"], savedir=str(RACINE / v["dossier_modele"]),
            run_opts={"device": device})
        self.modele.eval()

    @torch.no_grad()
    def embedding(self, x: np.ndarray) -> np.ndarray:
        """Embedding L2-normalisé d'un signal 16 kHz mono."""
        t = torch.from_numpy(x).float().unsqueeze(0).to(self.device)
        e = self.modele.encode_batch(t).squeeze().cpu().numpy()
        return e / (np.linalg.norm(e) + 1e-12)

    @staticmethod
    def empreinte(embeddings: list[np.ndarray]) -> np.ndarray:
        """Empreinte vocale = moyenne des embeddings normalisés, renormalisée."""
        m = np.mean(embeddings, axis=0)
        return m / (np.linalg.norm(m) + 1e-12)

    @staticmethod
    def cosinus(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
