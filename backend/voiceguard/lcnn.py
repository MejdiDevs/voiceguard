"""LCNN (Light CNN) avec activation Max-Feature-Map — module B (anti-spoofing).

Activation MFM : une convolution produit 2N canaux ; on garde, élément par élément,
le maximum entre les deux moitiés → N canaux. C'est une non-linéarité à compétition
qui réalise aussi une sélection de caractéristiques.
"""
import torch
import torch.nn as nn


class MFM(nn.Module):
    def forward(self, x):
        a, b = torch.chunk(x, 2, dim=1)
        return torch.max(a, b)


class MFMLineaire(nn.Module):
    def __init__(self, entree, sortie):
        super().__init__()
        self.fc = nn.Linear(entree, 2 * sortie)

    def forward(self, x):
        a, b = torch.chunk(self.fc(x), 2, dim=-1)
        return torch.max(a, b)


def conv_mfm(e, s, k, p=0):
    return nn.Sequential(nn.Conv2d(e, 2 * s, k, padding=p), MFM())


class LCNN(nn.Module):
    """Entrée [B, 1, 60, T] → logits [B, 2] (0 = spoof, 1 = voix réelle)."""

    def __init__(self):
        super().__init__()
        self.traits = nn.Sequential(
            conv_mfm(1, 32, 5, 2), nn.MaxPool2d(2, 2),
            conv_mfm(32, 32, 1), nn.BatchNorm2d(32),
            conv_mfm(32, 48, 3, 1), nn.MaxPool2d(2, 2), nn.BatchNorm2d(48),
            conv_mfm(48, 48, 1), nn.BatchNorm2d(48),
            conv_mfm(48, 64, 3, 1), nn.MaxPool2d(2, 2),
            conv_mfm(64, 64, 1), nn.BatchNorm2d(64),
            conv_mfm(64, 32, 3, 1), nn.BatchNorm2d(32),
            conv_mfm(32, 32, 1), nn.BatchNorm2d(32),
            conv_mfm(32, 32, 3, 1), nn.MaxPool2d(2, 2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.tete = nn.Sequential(
            nn.Dropout(0.7), MFMLineaire(32, 80), nn.BatchNorm1d(80), nn.Linear(80, 2))

    def forward(self, x):
        z = self.pool(self.traits(x)).flatten(1)
        return self.tete(z)
