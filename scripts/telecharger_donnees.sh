#!/usr/bin/env bash
# Télécharge les jeux de données publics (reprise possible avec -c). Usage : bash scripts/telecharger_donnees.sh [librispeech|asvspoof|tout]
set -euo pipefail
cd "$(dirname "$0")/../data/raw"
cible="${1:-tout}"
if [[ "$cible" == "librispeech" || "$cible" == "tout" ]]; then
  echo ">> LibriSpeech test-clean (346 Mo, CC BY 4.0)"
  [[ -d LibriSpeech/test-clean ]] || {
    wget -c https://openslr.trmal.net/resources/12/test-clean.tar.gz
    tar xzf test-clean.tar.gz && rm test-clean.tar.gz; }
fi
if [[ "$cible" == "asvspoof" || "$cible" == "tout" ]]; then
  echo ">> ASVspoof 2019 LA (7,12 Go, ODC-By)"
  [[ -d LA ]] || {
    wget -c -O LA.zip https://datashare.ed.ac.uk/bitstreams/a9f87c35-f055-4015-80e2-2fdff0d46269/download
    unzip -q LA.zip && rm LA.zip; }
fi
echo "Terminé."
