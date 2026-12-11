#!/usr/bin/env bash
# Suite du pipeline : une fois le LCNN (LA seul) entraîné et évalué, génère les clones d'adaptation, affine, re-teste.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
journal() { echo "[$(date +%H:%M:%S)] $*"; }
until grep -q "terminé" resultats/pipeline.log 2>/dev/null; do sleep 30; done
[ -f models/lcnn_la.pt ] || cp models/lcnn.pt models/lcnn_la.pt          # sauvegarde du modèle LA seul
journal "génération des clones d'adaptation (XTTS, GPU libre)"
[ "$(find data/adaptation/clone -name '*.wav' 2>/dev/null | wc -l)" -ge 340 ] || \
  .venv-clone/bin/python scripts/generer_clones.py --lot data/adaptation/taches_clonage.json || exit 1
journal "adaptation de domaine"; $PY scripts/affiner_lcnn.py || exit 1
journal "ré-agrégation des résultats"; $PY scripts/evaluer_antispoof.py && $PY scripts/evaluer.py
journal "adaptation terminée"
