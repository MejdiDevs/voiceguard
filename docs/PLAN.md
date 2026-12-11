# VoiceGuard — Plan technique détaillé

Authentification du locuteur et détection des voix clonées par IA.
Ce document précise le cahier des charges : données, modèles, activations, hyperparamètres, protocoles d'évaluation et scénarios de test.

> **Écart assumé avec le cahier des charges** : l'interface est en **React** (et non Streamlit), au choix de l'étudiant, pour un rendu sur mesure. Le back-end est en **FastAPI**. Tout le reste (outils gratuits, traitement local, BNF1–BNF7) est conservé.

---

## 1. Vue d'ensemble

```
 audio (WAV/MP3/FLAC/micro)
        │
        ▼
 Prétraitement commun (BF2)  ── mono 16 kHz → normalisation RMS → suppression des silences (VAD énergie)
        │
   ┌────┴─────────────────────────┐
   ▼                              ▼
 Module A : vérification        Module B : anti-spoofing
 ECAPA-TDNN (SpeechBrain)       LFCC(60 = 20+Δ+ΔΔ) → LCNN (MFM)
 embedding 192-d                 → P(voix réelle)
 cosinus vs empreinte enrôlée
   │                              │
   └────────────┬─────────────────┘
                ▼
        Fusion à règle ET (BF6)
   accepté  = (cos ≥ θ_A) ET (P_réelle ≥ θ_B)
   refusé « mauvais locuteur » si cos < θ_A
   refusé « voix suspecte »   si cos ≥ θ_A et P_réelle < θ_B
```

La règle de fusion est volontairement simple et lisible : les deux modules sont indépendants (pas de score combiné opaque), ce qui permet de mesurer chaque module seul puis le système complet (expérience 3).

## 2. Données — sources vérifiées

| Jeu | Usage | Taille | Licence | Lien |
|---|---|---|---|---|
| ASVspoof 2019 LA | entraînement + évaluation anti-spoofing ; essais ASV pour l'expérience 3 | `LA.zip` = **7,12 Go** | ODC-By | https://datashare.ed.ac.uk/handle/10283/3336 (téléchargement direct : https://datashare.ed.ac.uk/bitstreams/a9f87c35-f055-4015-80e2-2fdff0d46269/download) |
| LibriSpeech test-clean | évaluation de la vérification (sans inscription) | **346 Mo** | CC BY 4.0 | https://www.openslr.org/12 (`https://openslr.trmal.net/resources/12/test-clean.tar.gz`) |
| VoxCeleb1-O | évaluation de référence (si l'accès est accordé) | ~1 Go (test) | académique | site officiel VoxCeleb (sur demande) |
| Enregistrements personnels | démo : vraie voix + clones | quelques Mo | — | enregistrés par l'étudiant |

Structure de ASVspoof 2019 LA (README officiel) : `ASVspoof2019_LA_train` (20 locuteurs), `_dev` (10), `_eval` (48), protocoles `ASVspoof2019_LA_cm_protocols` (étiquettes bona fide / spoof) et `ASVspoof2019_LA_asv_protocols` (essais de vérification cible / non-cible / spoof). Algorithmes : A01–A06 en train/dev ; A07–A19 en eval (A16 = A04, A19 = A06). **Les noms exacts des fichiers de protocole sont lus dans l'archive, pas devinés.**

## 3. Module A — Vérification du locuteur

### 3.1 Modèle
- **ECAPA-TDNN** pré-entraîné `speechbrain/spkrec-ecapa-voxceleb` (Apache-2.0), entraîné sur VoxCeleb1+2 ; EER publié **0,80 %** sur VoxCeleb1-test nettoyé (fiche du modèle).
- Entrée : 16 kHz mono. Les hyperparamètres exacts (Fbank, canaux, dilatations) sont dans `models/ecapa/hyperparams.yaml` après le premier téléchargement — c'est la référence, la description ci-dessous est celle de l'article ECAPA-TDNN.
- Architecture : conv1d initiale → 3 blocs **SE-Res2Net** (dilatations 2, 3, 4) → concaténation multi-couches → **pooling statistique attentif** → couche linéaire → embedding (**192 dimensions, vérifié** par test de fumée).
- **Activations** : ReLU dans les blocs, `Tanh` dans le module d'attention, Softmax temporel pour les poids d'attention, Sigmoïde dans les blocs Squeeze-Excitation. Fonction de coût d'entraînement d'origine : **AAM-Softmax** (marge angulaire) — utilisée uniquement à l'entraînement d'origine, non ré-entraînée ici.
- Inférence seule (aucun entraînement), CPU suffisant.

### 3.2 Enrôlement et score
- 3 à 5 enregistrements → embeddings → **L2-normalisation** de chacun → moyenne → **L2-normalisation** → empreinte (192 floats stockés ; **aucun audio conservé**, BNF4).
- Score : **similarité cosinus** entre l'embedding de test et l'empreinte.
- Seuil θ_A : fixé au **point EER** sur les essais LibriSpeech test-clean (mesuré : EER 1,11 %, seuil 0,32 sur 40 locuteurs). Un mode « strict » (FAR = 1 %) n'est pas implémenté : à ajouter si le temps le permet.
- Mode 1:N (BF7) : cosinus contre toutes les empreintes ; si le meilleur score < θ_A → « inconnu » (identification en ensemble ouvert).

### 3.3 Baseline historique (MFCC + GMM-UBM)
**Non réalisée dans cette version** (hors des 3 expériences imposées) ; la comparaison d'ECAPA se fait avec la valeur publiée dans la littérature. À ajouter si le rapport l'exige.

## 4. Module B — Anti-spoofing

### 4.1 Caractéristiques LFCC
- Fenêtre 25 ms (400 échantillons), pas 10 ms (160), FFT 512, **60 filtres linéaires** (bancs de filtres espacés linéairement de 0 à 8 kHz), 20 coefficients DCT, + Δ + ΔΔ → **60 dimensions** par trame.
- Les filtres linéaires (et non Mel) conservent la résolution fréquentielle dans les hautes fréquences où se trouvent les artefacts des vocodeurs.

### 4.2 Baseline GMM
- Deux GMM à **256 composantes diagonales** (une bona fide, une spoof), 20 itérations EM.
- Score = log-vraisemblance(bona fide) − log-vraisemblance(spoof), moyenné sur les trames.
- Référence ASVspoof 2019 : EER eval ≈ 8–9 % (LFCC-GMM) — à reconfirmer par nos propres expériences.

### 4.3 Réseau principal : LCNN (Light CNN)
- Entrée : LFCC `[1 × 60 × T]`, recadré/répété à **T = 400 trames (≈ 4 s)**.
- **Activation Max-Feature-Map (MFM)** : une convolution produit 2N canaux, on prend le maximum élément par élément entre les deux moitiés → N canaux. C'est une non-linéarité de type compétition qui sert aussi de sélection de caractéristiques ; c'est elle qui rend le réseau « léger ».
- Architecture (variante LCNN d'ASVspoof 2019) :

| Bloc | Opérations | Sortie |
|---|---|---|
| 1 | Conv 5×5 (→64) + MFM → 32, MaxPool 2×2 | 32 |
| 2 | Conv 1×1 (→64) + MFM → 32, BatchNorm, Conv 3×3 (→96) + MFM → 48, MaxPool 2×2, BatchNorm | 48 |
| 3 | Conv 1×1 (→96) + MFM → 48, BatchNorm, Conv 3×3 (→128) + MFM → 64, MaxPool 2×2 | 64 |
| 4 | Conv 1×1 (→128) + MFM → 64, BatchNorm, Conv 3×3 (→64) + MFM → 32, BatchNorm, Conv 1×1 (→64) + MFM → 32, BatchNorm, Conv 3×3 (→64) + MFM → 32, MaxPool 2×2 | 32 |
| Tête | pooling adaptatif moyen → Dropout 0,7 → Linéaire (→160) + MFM → 80 → BatchNorm → Linéaire (→2) | logits |

- Sortie : Softmax à 2 classes → **P(voix réelle)**.
- Perte : **entropie croisée pondérée** (la partition train de LA est ≈ 1 bona fide pour 9 spoof : poids classe ≈ [1 ; 9⁻¹ inversé]).
- Optimiseur : **Adam**, lr = 3·10⁻⁴, décroissance cosinus, weight-decay 1·10⁻⁴, batch 64, 30 époques max, arrêt anticipé sur l'EER de dev. Graine fixée (BNF6).
- Augmentation (entraînement sur LA) : bruit blanc (SNR 15–30 dB, 60 % des exemples), gain ±6 dB, découpe temporelle aléatoire. **Pas de codec en phase LA** : les codecs sont introduits à l'étape d'adaptation (§4.5).
- Durée **mesurée** sur RTX 3050 4 Go : ≈ 5 min par époque, soit jusqu'à ≈ 2 h 30 pour 30 époques (arrêt anticipé après 6 époques sans progrès). Sur Colab T4 l'ordre de grandeur est similaire ; le critère BNF3 (< 2 h) est tenu grâce à l'arrêt anticipé ou en réduisant `--epoques`.

### 4.5 Adaptation de domaine (clones XTTS, micro, codecs)
Constat expérimental (avant adaptation, modèle LA seul, 2ᵉ époque) : les clones XTTS-v2 reçoivent P(réelle) ≈ 0,95 et un MP3 32 kbit/s d'une vraie voix reçoit 0,02 — le réseau a appris le domaine de LA, pas la « fausseté ». D'où :
- corpus `data/adaptation/` : voix réelles LibriSpeech (autre domaine que VCTK) + clones XTTS-v2 des mêmes locuteurs ; découpage **par locuteur** : 20 locuteurs d'adaptation, 10 de test, 4 de démonstration, tous disjoints ;
- chaque fichier est vu sous 6 variantes **pour les deux classes** (original, MP3 64 k, MP3 32 k, bruit 5–30 dB, aller-retour 48 kHz, passe-bas 6–7,5 kHz) afin qu'aucune transformation ne devienne un indice de « faux » ;
- affinage à lr = 5·10⁻⁵ avec mélange de lots (clones/réels adaptation + LA pour limiter l'oubli) ; le modèle LA seul est conservé (`lcnn_la.pt`) pour l'expérience 2 ;
- seuil θ_B recalibré sur le point EER des 10 locuteurs de test.
**Limites à écrire dans le rapport** : les locuteurs de test sont inconnus, mais le **générateur (XTTS-v2) est le même** et la liste de phrases d'adaptation recoupe celle des clones de test ; un autre synthétiseur (non vu) ne sera pas forcément détecté. Les clones de la démonstration mesurent la généralisation aux locuteurs, pas aux générateurs.

### 4.4 Extension optionnelle
wav2vec 2.0 / WavLM (gelé) + classifieur léger (moyenne temporelle → Linéaire 768→128, ReLU → 2) — utile si le LCNN généralise mal aux clones XTTS (cf. §7).

## 5. Pièges méthodologiques maîtrisés dès la conception

1. **Raccourci du silence** : dans ASVspoof 2019 LA, la durée des silences début/fin est corrélée à l'étiquette (Müller et al., 2021). → Les modèles anti-spoofing sont entraînés **sur de l'audio sans silences**, avec exactement le même prétraitement qu'en inférence (une seule fonction partagée).
2. **Décalage de domaine** : LA bona fide = studio (VCTK) ; la démo utilise un micro d'ordinateur portable et des clones XTTS-v2 (absents de LA). → On teste le modèle entraîné sur ~10 clones XTTS + ~10 prises micro **avant** de polir l'interface. En cas d'échec : affinage sur des clones XTTS de locuteurs LibriSpeech (découpage disjoint par locuteur) et/ou extension wav2vec 2.0. Les limites seront discutées honnêtement dans le rapport.
3. **Enregistrement navigateur** : capture en PCM via AudioWorklet (WAV 16 bits), pas de `MediaRecorder` webm/opus qui ajouterait un codec avec perte.
4. **Rejeu (replay)** : non couvert par LA (c'est PA). Le rejeu est simulé en démo (haut-parleur + micro) et signalé comme limite connue.

## 6. Évaluation (BF9)

- **EER** : seuil où FAR = FRR (interpolation sur la courbe ROC). **minDCF** (p_cible = 0,01) en complément.
- Courbes : **DET** (échelle probit), **ROC**, histogrammes des scores.
- Expérience 1 : vérification seule, LibriSpeech test-clean (≈ 37 000 essais cible/non-cible générés avec graine fixe) ; VoxCeleb1-O si disponible. Cible : EER < 3 %.
- Expérience 2 : anti-spoofing sur LA eval, par attaque (A07–A19) : GMM vs LCNN. Cible : EER < 10 %.
- Expérience 3 : système complet avec les essais ASV de LA (cibles, non-cibles, spoofs) : **taux d'acceptation des attaques** (SPOOF accepté) sans module B, puis avec module B. Si le protocole ASV n'est pas utilisable, essais construits : cible + clones XTTS du cible.
- Latence : mesure CPU pour 5 s d'audio (cible < 2 s), journalisée au démarrage.

## 7. Cas de test de démonstration (acceptance)

Fichier `demo/cas_de_test.csv` + script `scripts/lancer_cas_de_test.py` qui envoie chaque cas à l'API et affiche réussite/échec.

| # | Cas | Identité annoncée | Décision attendue |
|---|---|---|---|
| 1 | Vraie voix de l'étudiant (non utilisée à l'enrôlement) | l'étudiant | ✅ accepté |
| 2 | Autre personne réelle | l'étudiant | ❌ mauvais locuteur |
| 3 | **Clone XTTS de l'étudiant** | l'étudiant | ❌ voix suspecte |
| 4 | Clone XTTS d'une autre personne | l'étudiant | ❌ mauvais locuteur (ou suspect) |
| 5 | TTS générique (non cloné) | l'étudiant | ❌ mauvais locuteur / suspect |
| 6 | Rejeu haut-parleur → micro | l'étudiant | ❌ suspect (limite connue) |
| 7 | Échantillons ASVspoof eval A07–A19 | locuteur LA | ❌ suspect |
| 8 | 1:N avec un locuteur non enrôlé | — | « inconnu » |
| 9 | Même voix + bruit (SNR 10 dB) | l'étudiant | ✅ accepté (robustesse) |
| 10 | Même voix en MP3 32 kbit/s | l'étudiant | ✅ accepté |
| 11 | Fichier stéréo 44,1 kHz | l'étudiant | ✅ accepté (rééchantillonnage) |
| 12 | Silence seul | l'étudiant | erreur claire « aucune parole détectée » |
| 13 | Audio < 1 s | l'étudiant | erreur « enregistrement trop court » |
| 14 | Fichier corrompu | l'étudiant | erreur « fichier illisible » |
| 15 | Identité non enrôlée | « inconnu » | erreur « locuteur non enrôlé » |
| 16 | Enrôlement avec < 3 fichiers | — | erreur « 3 enregistrements minimum » |

## 8. Génération des voix clonées (local, BNF4)

- **XTTS-v2** (Coqui, licence **CPML non commerciale**, acceptable pour un projet scolaire) ; français pris en charge ; clonage à partir d'un échantillon de ~6 s ; sortie 24 kHz (rééchantillonnée à 16 kHz).
- Installé dans un **environnement séparé** (`.venv-clone`) car ses dépendances (transformers, versions Python) divergent du runtime de l'application ; c'est un outil hors-ligne, pas un module du produit.
- Script : `scripts/generer_clones.py` — clone la voix de l'étudiant et de N locuteurs LibriSpeech sur des phrases fixes.

## 9. Architecture logicielle

```
voiceguard/
  backend/voiceguard/   prétraitement, verification, antispoof, fusion, stockage, API FastAPI
  frontend/             React + Vite
  scripts/              télécharger_donnees, evaluer, entrainer, generer_clones, cas_de_test
  notebooks/            entraînement Colab
  models/               poids LCNN, GMM
  data/                 jeux de données (ignorés par git)
  demo/                 exemples de test
  resultats/            EER, DET, ROC
  config.yaml           toute la configuration (BNF6)
```

Une commande par étape (BNF7) via un `Makefile`.

## 10. Ordre de réalisation

1. Squelette, configuration, graines. 2. Prétraitement + ECAPA + EER LibriSpeech. 3. API FastAPI. 4. Interface React. 5. LFCC + GMM + LCNN + notebook Colab. 6. Clones XTTS. 7. Cas de test. 8. Figures d'évaluation + rapport.

## 11. Références

- Desplanques et al., *ECAPA-TDNN*, Interspeech 2020 (arXiv 2005.07143).
- Wu et al., *A Light CNN for Deep Face Representation with Noisy Labels* (MFM, 2018) ; Lavrentyeva et al., *STC antispoofing systems for ASVspoof 2019*.
- Todisco et al., *ASVspoof 2019: Future Horizons in Spoofed and Fake Audio Detection*, Interspeech 2019.
- Müller et al., *Speech is Silver, Silence is Golden: What do ASVspoof-trained Models Really Learn?*, 2021.
- Baevski et al., *wav2vec 2.0*, NeurIPS 2020.


## 12. Mesures obtenues (à compléter par `make systeme`)
- Expérience 1 : EER vérification **1,11 %** (LibriSpeech test-clean, 40 locuteurs) — cible < 3 % ✔.
- Latence : **0,32 s** pour 5 s d'audio sur CPU (cible < 2 s) ✔.
- Expérience 2 (ASVspoof 2019 LA, eval, attaques A07–A19 jamais vues à l'entraînement) :
  GMM **13,9 %**, LCNN **22,3 %**, LCNN adapté **22,5 %** → la cible < 10 % n'est **pas atteinte**.
  EER sur dev (attaques A01–A06 vues) : LCNN 3,1 %. L'écart dev → eval montre la faible généralisation aux attaques inconnues
  (A10, A12, A18 : 40–52 % d'EER pour le LCNN). Le GMM généralise mieux ici que le LCNN, comme le décrit la littérature.
- Expérience 3 (système complet, 6000 essais ASV) : attaques acceptées **74,2 % → 32,5 %** avec le détecteur adapté
  (23,4 % avec le LCNN seul, mais 10,7 % de cibles rejetées à tort contre 4,1 %) ; cibles rejetées à tort 0,2 % → 4,1 %.
- Adaptation de domaine (20 locuteurs d'adaptation, 10 locuteurs de test jamais vus) : EER réel / clone XTTS **49 % → 12 %**
  (aléa avant adaptation). Coût : l'EER dev LA passe de 2,4 % à 6,7 %. Seuil P(réelle) recalibré : 0,17.
- Cas de démonstration : **31/36** conformes. Les 5 échecs sont des clones XTTS acceptés (loc1089 n°2, loc4970 n°2, loc7021 n°1–3) ;
  le rejeu simulé (informatif) est accepté. Le détecteur est sensible au filtre de rééchantillonnage (un 44,1 kHz fabriqué par
  librosa est rejeté à 0,04, celui fabriqué par ffmpeg passe à 0,66) : limite à citer dans le rapport.
- Observation sur la démo : ECAPA seul **accepte** plusieurs clones XTTS (les 12 clones des 4 locuteurs de démonstration obtiennent un cosinus de 0,35 à 0,65 pour un seuil de 0,32, donc 12 sur 12 passent la vérification) : c'est précisément le problème que le module B doit résoudre.
