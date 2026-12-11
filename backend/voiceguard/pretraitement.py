"""Prétraitement audio partagé par l'entraînement ET l'inférence (BF2).

Une seule fonction pour les deux : c'est indispensable pour que le modèle
voie à l'entraînement exactement ce qu'il verra en démonstration
(notamment l'absence de silences, cf. Müller et al., 2021).
"""
from __future__ import annotations
import subprocess
import numpy as np
from .erreurs import ErreurVoiceGuard


def decoder(source: str | bytes, frequence: int = 16000) -> np.ndarray:
    """Décode n'importe quel format (WAV, MP3, FLAC, WebM...) en mono flottant 16 kHz via ffmpeg.

    `source` est soit un chemin de fichier, soit les octets du fichier.
    """
    cmd = ["ffmpeg", "-v", "error", "-i", "pipe:0" if isinstance(source, bytes) else source,
           "-f", "f32le", "-ac", "1", "-ar", str(frequence), "pipe:1"]
    try:
        res = subprocess.run(cmd, input=source if isinstance(source, bytes) else None,
                             capture_output=True, timeout=60)
    except subprocess.TimeoutExpired as e:
        raise ErreurVoiceGuard("Le décodage du fichier a pris trop de temps.", "decodage_lent") from e
    if res.returncode != 0 or not res.stdout:
        raise ErreurVoiceGuard("Fichier audio illisible ou corrompu.", "fichier_illisible")
    return np.frombuffer(res.stdout, dtype=np.float32).copy()


def supprimer_silences(x: np.ndarray, cfg_vad: dict, frequence: int) -> np.ndarray:
    """VAD à énergie : retire les trames plus de N dB sous le maximum, garde une marge."""
    fen = int(frequence * cfg_vad["fenetre_ms"] / 1000)
    pas = int(frequence * cfg_vad["pas_ms"] / 1000)
    if len(x) < fen:
        return x
    nb = 1 + (len(x) - fen) // pas
    idx = np.arange(fen)[None, :] + pas * np.arange(nb)[:, None]
    energie_db = 10 * np.log10(np.mean(x[idx] ** 2, axis=1) + 1e-12)
    parole = energie_db > energie_db.max() - cfg_vad["seuil_db_sous_max"]
    marge = int(cfg_vad["marge_ms"] / cfg_vad["pas_ms"])
    if marge:
        parole = np.convolve(parole, np.ones(2 * marge + 1), mode="same") > 0
    masque = np.zeros(len(x), dtype=bool)
    for i in np.flatnonzero(parole):
        masque[i * pas: i * pas + fen] = True
    return x[masque]


def pretraiter(source, cfg: dict, strict: bool = True) -> np.ndarray:
    """Chaîne complète : décodage → mono 16 kHz → normalisation RMS → suppression des silences.

    strict=False (entraînement) : ne refuse pas les enregistrements courts, rend ce qui reste.
    """
    a = cfg["audio"]
    x = decoder(source, a["frequence"]) if isinstance(source, (bytes, str)) else np.asarray(source, np.float32)
    if len(x) == 0 or not np.isfinite(x).all():
        raise ErreurVoiceGuard("Fichier audio illisible ou corrompu.", "fichier_illisible")
    x = x - np.mean(x)                                  # retire la composante continue
    if np.max(np.abs(x)) < 1e-4:
        raise ErreurVoiceGuard("Aucune parole détectée : l'enregistrement est silencieux.", "silence")
    x = x[: int(a["duree_max_s"] * a["frequence"])]
    rms = np.sqrt(np.mean(x ** 2)) + 1e-9
    x = np.clip(x * (a["rms_cible"] / rms), -1.0, 1.0)  # normalisation RMS
    y = supprimer_silences(x, a["vad"], a["frequence"])
    x = y if (len(y) > 0 or strict) else x
    if strict and len(x) < a["duree_min_s"] * a["frequence"]:
        raise ErreurVoiceGuard(
            "Enregistrement trop court : moins d'une seconde de parole détectée.", "trop_court")
    return x.astype(np.float32)
