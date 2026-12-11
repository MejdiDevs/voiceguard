"""Chargement de la configuration et fixation des graines aléatoires."""
from pathlib import Path
import random
import numpy as np
import yaml

RACINE = Path(__file__).resolve().parents[2]


def charger_config(chemin: Path | None = None) -> dict:
    """Lit config.yaml à la racine du projet."""
    with open(chemin or RACINE / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def fixer_graines(graine: int) -> None:
    """Rend les expériences reproductibles."""
    random.seed(graine)
    np.random.seed(graine)
    try:
        import torch
        torch.manual_seed(graine)
        torch.cuda.manual_seed_all(graine)
    except ImportError:
        pass
