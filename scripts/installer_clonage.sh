#!/usr/bin/env bash
# Environnement SÉPARÉ pour le clonage vocal (XTTS-v2, licence CPML non commerciale).
# Outil hors-ligne de fabrication des exemples d'attaque ; ne fait pas partie de l'application.
set -euo pipefail
cd "$(dirname "$0")/.."
uv venv --python 3.11 .venv-clone
uv pip install --python .venv-clone/bin/python "coqui-tts" "torch==2.5.1" "torchaudio==2.5.1" "transformers<4.50" soundfile numpy
echo "Environnement de clonage prêt (.venv-clone)."
