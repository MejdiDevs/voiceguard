"""Génère des voix clonées avec XTTS-v2 (local, aucune donnée envoyée à l'extérieur — BNF4).

À lancer avec l'environnement de clonage :
  .venv-clone/bin/python scripts/generer_clones.py --reference REF.wav --texte "…" --langue fr --sortie demo/clones/x.wav
ou en lot, depuis un fichier JSON de tâches (voir construire_demo.py) :
  .venv-clone/bin/python scripts/generer_clones.py --lot taches.json
Chaque tâche : {"reference": "...wav", "texte": "...", "langue": "en|fr", "sortie": "...wav"}
Sans --reference mais avec "voix_integree": nom d'une voix interne XTTS → synthèse générique non clonée.
"""
import argparse, json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference"); ap.add_argument("--texte"); ap.add_argument("--langue", default="fr")
    ap.add_argument("--sortie"); ap.add_argument("--lot")
    a = ap.parse_args()
    taches = json.load(open(a.lot, encoding="utf-8")) if a.lot else [
        {"reference": a.reference, "texte": a.texte, "langue": a.langue, "sortie": a.sortie}]

    import os
    os.environ["COQUI_TOS_AGREED"] = "1"   # accepte la licence CPML (non commerciale) — usage scolaire
    import torch
    from TTS.api import TTS
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cuda" if torch.cuda.is_available() else "cpu")
    for t in taches:
        Path(t["sortie"]).parent.mkdir(parents=True, exist_ok=True)
        if t.get("voix_integree"):
            tts.tts_to_file(text=t["texte"], speaker=t["voix_integree"], language=t["langue"], file_path=t["sortie"])
        else:
            tts.tts_to_file(text=t["texte"], speaker_wav=t["reference"], language=t["langue"], file_path=t["sortie"])
        print("OK", t["sortie"])


if __name__ == "__main__":
    main()
