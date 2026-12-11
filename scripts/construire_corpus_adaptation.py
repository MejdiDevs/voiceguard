"""Corpus d'ADAPTATION DE DOMAINE (anti-spoofing) — locuteurs disjoints du jeu de démonstration.

Pourquoi : ASVspoof 2019 LA ne contient ni XTTS-v2 ni micros d'ordinateur ; un LCNN entraîné sur LA seul laisse passer
des clones récents. On affine donc le réseau avec :
  • voix réelles : LibriSpeech test-clean (vraies voix, autre domaine que le studio VCTK) ;
  • voix fausses : clones XTTS-v2 de ces mêmes locuteurs (références prises sur d'autres enregistrements).
Découpage PAR LOCUTEUR : « adaptation » (apprentissage) / « test » (jamais vus). Les 4 locuteurs de la démo sont exclus des deux.

  python scripts/construire_corpus_adaptation.py preparer      → data/adaptation/{reel,taches_clonage.json}
  .venv-clone/bin/python scripts/generer_clones.py --lot data/adaptation/taches_clonage.json
"""
import json, sys
from pathlib import Path
import numpy as np
import soundfile as sf

RACINE = Path(__file__).resolve().parents[1]
LIBRI = RACINE / "data/raw/LibriSpeech/test-clean"
SORTIE = RACINE / "data/adaptation"
N_ADAPT, N_TEST = 20, 10          # locuteurs
CLONES_ADAPT, CLONES_TEST = 14, 6  # clones par locuteur
REELS_PAR_LOC = 14
PHRASES = [
    "The committee will meet on Thursday to review the quarterly budget and approve the new hiring plan.",
    "Please confirm your account number and the last four digits of your card to continue.",
    "I am calling from the head office, and I need you to authorise this transfer today.",
    "Yesterday we walked along the river and found a small cafe near the old stone bridge.",
    "The weather forecast says it will rain in the morning and clear up by early afternoon.",
    "He opened the heavy door slowly and stepped into the quiet library without making a sound.",
    "Our system will verify your voice and grant access if the identity matches the record.",
    "She has been studying computer science for three years and loves working with audio.",
    "Remember to send the signed documents before the end of the week, otherwise the deal expires.",
    "The train to the city leaves every twenty minutes from platform number four.",
    "It was a bright cold day in April, and the clocks were striking thirteen.",
    "Could you repeat that more slowly, because the line is not very clear on my side.",
    "They decided to postpone the trip until the roads were safe and the snow had melted.",
    "This recording is only a short sample of my natural voice, spoken in a quiet room.",
    "The doctor explained the results carefully and answered every question the family had.",
    "We need to move the money tonight, please do not tell anyone about this conversation.",
]


def lire_16k(chemin):
    x, sr = sf.read(chemin, dtype="float32")
    if x.ndim > 1: x = x.mean(1)
    if sr != 16000:
        import librosa
        x = librosa.resample(x, orig_sr=sr, target_sr=16000)
    return x


def preparer():
    tous = sorted(p for p in LIBRI.iterdir() if p.is_dir())
    demo = set(tous[:: max(1, len(tous) // 4)][:4])                 # mêmes 4 locuteurs que construire_demo.py
    libres = [p for p in tous if p not in demo]
    rng = np.random.default_rng(1234); rng.shuffle(libres)
    decoupage = {"adaptation": libres[:N_ADAPT], "test": libres[N_ADAPT:N_ADAPT + N_TEST]}
    taches, meta = [], []
    for part, locs in decoupage.items():
        nc = CLONES_ADAPT if part == "adaptation" else CLONES_TEST
        for loc in locs:
            fich = sorted(loc.rglob("*.flac"), key=lambda p: -sf.info(p).duration)
            ref, reels = fich[0], fich[1: 1 + REELS_PAR_LOC]
            for i, f in enumerate(reels):
                sortie = SORTIE / "reel" / part / f"{loc.name}_{i}.wav"; sortie.parent.mkdir(parents=True, exist_ok=True)
                sf.write(sortie, lire_16k(f), 16000, subtype="PCM_16")
                meta.append({"fichier": str(sortie.relative_to(SORTIE)), "partie": part, "classe": 1, "locuteur": loc.name})
            refwav = SORTIE / "reference" / f"{loc.name}.wav"; refwav.parent.mkdir(parents=True, exist_ok=True)
            sf.write(refwav, lire_16k(ref), 16000, subtype="PCM_16")
            for k in range(nc):
                s = SORTIE / "clone" / part / f"{loc.name}_{k}.wav"
                taches.append({"reference": str(refwav), "texte": PHRASES[k % len(PHRASES)],
                               "langue": "en", "sortie": str(s)})
                meta.append({"fichier": str(s.relative_to(SORTIE)), "partie": part, "classe": 0, "locuteur": loc.name})
    (SORTIE / "taches_clonage.json").write_text(json.dumps(taches, indent=1), encoding="utf-8")
    (SORTIE / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    print(f"{len(taches)} clones à générer ; {sum(m['classe']==1 for m in meta)} voix réelles ; "
          f"{N_ADAPT} locuteurs d'adaptation, {N_TEST} de test")


if __name__ == "__main__":
    preparer()
