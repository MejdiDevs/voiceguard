# Une commande par étape (BNF7). Exemple : make installer puis make donnees ...
PY=.venv/bin/python

installer:            ## Environnement Python 3.11 + interface React
	uv venv --python 3.11 .venv && uv pip install --python $(PY) -r requirements.txt
	cd frontend && npm install

donnees:              ## Télécharge LibriSpeech test-clean et ASVspoof 2019 LA (≈ 7,5 Go)
	bash scripts/telecharger_donnees.sh tout

verification:         ## Expérience 1 : EER de la vérification (LibriSpeech)
	$(PY) scripts/evaluer_verification.py

preparer:             ## Prétraite LA (suppression des silences)
	$(PY) scripts/preparer_la.py

entrainer:            ## Entraîne GMM de base puis LCNN
	$(PY) scripts/entrainer_gmm.py
	$(PY) scripts/entrainer_lcnn.py

antispoof:            ## Expérience 2 : GMM vs LCNN sur LA eval
	$(PY) scripts/evaluer_antispoof.py

systeme:              ## Expérience 3 + agrégation pour l'interface + figures
	$(PY) scripts/evaluer.py
	$(PY) scripts/figures.py

adaptation:           ## Clones d'adaptation + affinage du LCNN (domaine XTTS / micro)
	$(PY) scripts/construire_corpus_adaptation.py
	.venv-clone/bin/python scripts/generer_clones.py --lot data/adaptation/taches_clonage.json
	cp -n models/lcnn.pt models/lcnn_la.pt
	$(PY) scripts/affiner_lcnn.py

clonage:              ## Environnement XTTS séparé + clones de démonstration
	bash scripts/installer_clonage.sh
	$(PY) scripts/construire_demo.py preparer
	.venv-clone/bin/python scripts/generer_clones.py --lot demo/taches_clonage.json
	$(PY) scripts/construire_demo.py degrader

api:                  ## API sur :8000
	bash scripts/lancer_api.sh

interface:            ## Interface sur http://localhost:5173
	cd frontend && npm run dev

test-demo:            ## Test d'acceptation des cas de démonstration
	$(PY) scripts/lancer_cas_de_test.py
