"""Lecture des protocoles et des fichiers ASVspoof 2019 LA."""
from pathlib import Path
import numpy as np

RACINE_LA = None


def trouver_la(racine_projet: Path) -> Path:
    for c in [racine_projet / "data/raw/LA", racine_projet / "data/raw/LA/LA"]:
        if (c / "ASVspoof2019_LA_train").exists():
            return c
    raise FileNotFoundError("ASVspoof 2019 LA introuvable : lancez scripts/telecharger_donnees.sh asvspoof")


def lire_cm(la: Path, partie: str):
    """partie ∈ {train, dev, eval} → liste de (fichier_flac, étiquette 1=bona fide/0=spoof, attaque)."""
    protos = list((la / "ASVspoof2019_LA_cm_protocols").glob(f"*.{partie}.*"))
    protos = [p for p in protos if "cm" in p.name and f".{partie}." in p.name]
    if len(protos) != 1:
        raise FileNotFoundError(f"Protocole CM « {partie} » introuvable ou ambigu : {protos}")
    lignes = []
    for l in protos[0].read_text().splitlines():
        spk, fich, _, attaque, cle = l.split()
        lignes.append((la / f"ASVspoof2019_LA_{partie}" / "flac" / f"{fich}.flac",
                       1 if cle == "bonafide" else 0, attaque if attaque != "-" else "bona fide", spk))
    return lignes
