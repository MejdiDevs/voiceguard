# VoiceGuard

Prototype d'authentification vocale qui répond à deux questions à la fois : **est-ce la bonne personne, et est-ce une vraie voix humaine ?** Il repère le cas où quelqu'un fait jouer une voix clonée (générée par IA) de la cible.

## Fonctionnement
1. **Vérification du locuteur** : un ECAPA-TDNN pré-entraîné (SpeechBrain) transforme la voix en une empreinte de 192 nombres. Seules les empreintes sont stockées, jamais l'audio. Le score est la similarité cosinus avec l'empreinte enrôlée.
2. **Détection de voix fausse** : des caractéristiques LFCC entrent dans un LCNN (activation Max-Feature-Map) qui donne la probabilité que la voix soit réelle. Une baseline GMM est fournie pour comparer.
3. **Décision** : accepté uniquement si les deux contrôles passent. Sinon, le verdict est *mauvais locuteur* ou *voix suspecte*. L'identification 1 contre N est aussi disponible.

Tout s'exécute en local sur CPU, en moins de 0,4 s pour 5 s d'audio.

## Technologies
Python 3.11, PyTorch, SpeechBrain, FastAPI, React + Vite. L'interface est en français.

## Résultats (version honnête)
| Module | Résultat | Cible |
|---|---|---|
| Vérification du locuteur (LibriSpeech test-clean) | EER 1,11 % | < 3 % atteinte |
| Détecteur de voix fausse (ASVspoof 2019 LA eval, attaques inconnues) | GMM 13,9 %, LCNN 22,3 % | < 10 % **non atteinte** |
| Système complet, part d'attaques acceptées | 74 % sans détecteur, 32 % avec | |

- Le modèle de locuteur seul accepte tous les clones XTTS du jeu de démonstration : c'est la raison d'être du détecteur.
- Le détecteur a été affiné sur des voix réelles et des clones XTTS pour réduire l'écart de domaine. Test et entraînement utilisent le même générateur, ce gain est donc optimiste.
- 5 clones de démonstration sur 12 sont encore acceptés, et les attaques par rejeu physique ne sont pas couvertes par les données d'entraînement.

## Démarrage rapide
```bash
make installer     # environnement Python
make donnees       # télécharge LibriSpeech + ASVspoof 2019 LA (environ 8 Go)
make api           # backend sur :8000
make interface     # frontend sur :5173
make test-demo     # lance les 33 cas de démonstration
```
Le `Makefile` contient aussi l'entraînement et l'évaluation (`entrainer`, `antispoof`, `systeme`, `adaptation`, `clonage`).

## Organisation
- `backend/voiceguard/` : API et modèles
- `frontend/` : interface React
- `scripts/` : préparation des données, entraînement, évaluation, figures
- `demo/` : voix d'exemple, clones XTTS, fichiers dégradés, `cas_de_test.csv`
- `docs/PLAN.md` : plan technique complet et résultats mesurés
- `resultats/` : métriques et figures

## Licences
Poids ECAPA : Apache-2.0. ASVspoof 2019 LA : ODC-By. LibriSpeech : CC BY 4.0. Clones XTTS-v2 : Coqui CPML, usage non commercial uniquement.
