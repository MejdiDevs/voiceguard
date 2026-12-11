"""Stockage des empreintes vocales (BNF4 : aucun audio n'est conservé, seulement 192 nombres)."""
from __future__ import annotations
import json
import threading
from datetime import datetime
from pathlib import Path
import numpy as np


class Registre:
    def __init__(self, fichier: Path):
        self.fichier, self.verrou = fichier, threading.Lock()
        self.donnees: dict[str, dict] = {}
        if fichier.exists():
            self.donnees = json.loads(fichier.read_text(encoding="utf-8"))

    def _sauver(self):
        self.fichier.parent.mkdir(parents=True, exist_ok=True)
        self.fichier.write_text(json.dumps(self.donnees), encoding="utf-8")

    def enregistrer(self, nom: str, empreinte: np.ndarray, nb_echantillons: int):
        with self.verrou:
            self.donnees[nom] = {"empreinte": empreinte.tolist(), "n": nb_echantillons,
                                 "date": datetime.now().isoformat(timespec="seconds")}
            self._sauver()

    def obtenir(self, nom: str) -> np.ndarray | None:
        d = self.donnees.get(nom)
        return np.array(d["empreinte"], dtype=np.float32) if d else None

    def supprimer(self, nom: str) -> bool:
        with self.verrou:
            ok = self.donnees.pop(nom, None) is not None
            if ok:
                self._sauver()
            return ok

    def lister(self) -> list[dict]:
        return [{"nom": k, "n": v["n"], "date": v["date"]} for k, v in sorted(self.donnees.items())]

    def tous(self) -> dict[str, np.ndarray]:
        return {k: np.array(v["empreinte"], dtype=np.float32) for k, v in self.donnees.items()}
