#!/usr/bin/env bash
# Enchaîne tout le travail long, sans surveillance : attend les données, prétraite, entraîne, évalue.
# Journal : resultats/pipeline.log. Reprise possible : relancer le script (les étapes finies sont sautées).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
journal() { echo "[$(date +%H:%M:%S)] $*"; }

journal "attente de ASVspoof 2019 LA…"
until [ -d data/raw/LA ] && [ ! -f data/raw/LA.zip ]; do sleep 20; done   # LA.zip est supprimé après décompression
sleep 5
[ -f data/processed/la_eval.npz ]   || { journal "prétraitement LA"; $PY scripts/preparer_la.py train dev eval || exit 1; }
[ -f models/gmm_spoof.pkl ]         || { journal "GMM de base";       $PY scripts/entrainer_gmm.py || exit 1; }
[ -f models/lcnn.pt ]               || { journal "entraînement LCNN";  $PY scripts/entrainer_lcnn.py || exit 1; }
journal "évaluation anti-spoofing"; $PY scripts/evaluer_antispoof.py || exit 1
journal "évaluation système complet"; $PY scripts/evaluer.py || exit 1
journal "terminé"
