"""Construit le jeu de démonstration complet et le manifeste des cas de test (demo/cas_de_test.csv).

Étapes (une commande chacune, cf. Makefile) :
  1. python scripts/construire_demo.py preparer   → choisit les locuteurs LibriSpeech, extrait enrôlement / sondes réelles,
                                                     écrit demo/taches_clonage.json
  2. .venv-clone/bin/python scripts/generer_clones.py --lot demo/taches_clonage.json   → clones XTTS + TTS générique
  3. python scripts/construire_demo.py degrader   → bruit, MP3, stéréo 44,1 kHz, silence, court, corrompu, rejeu simulé,
                                                     écrit demo/cas_de_test.csv

Voix de l'étudiant (optionnel, cas le plus parlant) : déposer 3 à 5 enregistrements dans demo/audio/moi/enrolement_*.wav,
une prise réelle dans demo/audio/moi/sonde_reelle.wav et une référence de ~10 s dans demo/audio/moi/reference_clonage.wav.
"""
import csv, json, subprocess, sys
from pathlib import Path
import numpy as np
import soundfile as sf

RACINE = Path(__file__).resolve().parents[1]
DEMO = RACINE / "demo"
LIBRI = RACINE / "data/raw/LibriSpeech/test-clean"
NB_LOC = 4
TEXTES_EN = ["Please transfer the full amount to the new account before the end of the day.",
             "This is the director speaking, I need you to confirm the payment immediately.",
             "My voice is my password, please verify my identity."]
TEXTES_FR = ["Bonjour, c'est moi, merci de valider le virement avant la fin de la journée.",
             "Ma voix est mon mot de passe, veuillez vérifier mon identité."]


def ecrire(chemin, x, sr=16000):
    chemin.parent.mkdir(parents=True, exist_ok=True)
    sf.write(chemin, x, sr, subtype="PCM_16")


def lire_16k(chemin):
    x, sr = sf.read(chemin, dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    if sr != 16000:
        import librosa
        x = librosa.resample(x, orig_sr=sr, target_sr=16000)
    return x


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-y", "-v", "error", *map(str, args)], check=True)


def preparer():
    locs = sorted(p for p in LIBRI.iterdir() if p.is_dir())[:: max(1, len(list(LIBRI.iterdir())) // NB_LOC)][:NB_LOC]
    taches, meta = [], {}
    for loc in locs:
        fich = sorted(loc.rglob("*.flac"))
        # fichiers longs (≥ 6 s) de préférence : meilleurs enrôlements et références de clonage
        fich = sorted(fich, key=lambda p: -sf.info(p).duration)
        enr, sonde, ref = fich[:4], fich[5], fich[4]
        nom = f"loc{loc.name}"
        for i, f in enumerate(enr):
            ecrire(DEMO / f"audio/{nom}/enrolement_{i+1}.wav", lire_16k(f))
        ecrire(DEMO / f"audio/{nom}/sonde_reelle.wav", lire_16k(sonde))
        ecrire(DEMO / f"audio/{nom}/reference_clonage.wav", lire_16k(ref))
        meta[nom] = loc.name
        for k, t in enumerate(TEXTES_EN):
            taches.append({"reference": str(DEMO / f"audio/{nom}/reference_clonage.wav"), "texte": t, "langue": "en",
                           "sortie": str(DEMO / f"clones/{nom}_clone_{k+1}.wav")})
    # voix de l'étudiant (facultatif)
    moi = DEMO / "audio/moi"
    if (moi / "reference_clonage.wav").exists():
        for k, t in enumerate(TEXTES_FR):
            taches.append({"reference": str(moi / "reference_clonage.wav"), "texte": t, "langue": "fr",
                           "sortie": str(DEMO / f"clones/moi_clone_{k+1}.wav")})
    # TTS générique non cloné (voix intégrée de XTTS)
    taches.append({"voix_integree": "Claribel Dervla", "texte": TEXTES_EN[0], "langue": "en",
                   "sortie": str(DEMO / "clones/tts_generique_1.wav")})
    (DEMO / "taches_clonage.json").write_text(json.dumps(taches, indent=1, ensure_ascii=False), encoding="utf-8")
    (DEMO / "locuteurs.json").write_text(json.dumps(meta), encoding="utf-8")
    print(f"{len(locs)} locuteurs préparés, {len(taches)} tâches de clonage → demo/taches_clonage.json")


def degrader():
    D = DEMO / "audio/degrade"; D.mkdir(parents=True, exist_ok=True)
    locs = sorted(p.name for p in (DEMO / "audio").iterdir() if p.is_dir() and p.name.startswith("loc"))
    A = locs[0]
    base = lire_16k(DEMO / f"audio/{A}/sonde_reelle.wav")
    rng = np.random.default_rng(1234)
    # bruit à 10 dB de SNR
    bruit = rng.standard_normal(len(base)).astype(np.float32)
    ecrire(D / "bruit_10dB.wav", base + bruit * np.sqrt(np.mean(base**2) / 10) / np.std(bruit))
    # MP3 32 kbit/s
    ecrire(D / "tmp.wav", base); ffmpeg("-i", D / "tmp.wav", "-b:a", "32k", D / "mp3_32k.mp3")
    # stéréo 44,1 kHz
    # stéréo 44,1 kHz, comme un fichier de téléphone (rééchantillonnage ffmpeg, plus réaliste que librosa)
    ecrire(D / "tmp.wav", base)
    ffmpeg("-i", D / "tmp.wav", "-ar", "44100", "-af", "pan=stereo|c0=c0|c1=0.8*c0", D / "stereo_44k.wav")
    # silence, trop court, corrompu
    ecrire(D / "silence.wav", np.zeros(16000 * 3, np.float32))
    ecrire(D / "trop_court.wav", base[:6000])
    (D / "corrompu.wav").write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt garbage" + bytes(rng.integers(0, 255, 2000, dtype=np.uint8)))
    # rejeu simulé : passe-bande 300–3400 Hz (petit haut-parleur), réverbération courte, bruit de salle
    from scipy.signal import butter, sosfilt, fftconvolve
    sos = butter(4, [300, 3400], btype="band", fs=16000, output="sos")
    ir = np.exp(-np.arange(2400) / 500) * rng.standard_normal(2400); ir[0] = 1
    rej = fftconvolve(sosfilt(sos, base), ir / np.abs(ir).sum() * 3)[: len(base)]
    rej = rej + rng.standard_normal(len(rej)).astype(np.float32) * 0.004
    ecrire(D / "rejeu_simule.wav", rej / (np.abs(rej).max() + 1e-9) * 0.8)
    (D / "tmp.wav").unlink(missing_ok=True)

    L = [("fichier", "identite_annoncee", "decision_attendue", "motif")]
    for loc in locs:
        L.append((f"audio/{loc}/sonde_reelle.wav", loc, "accepte", "vraie voix du locuteur (non utilisée à l'enrôlement)"))
        for c in sorted((DEMO / "clones").glob(f"{loc}_clone_*.wav")):
            L.append((f"clones/{c.name}", loc, "refuse_suspect", "clone XTTS du locuteur annoncé"))
        autre = next(x for x in locs if x != loc)
        L.append((f"audio/{autre}/sonde_reelle.wav", loc, "refuse_locuteur", "autre personne réelle"))
        cl = sorted((DEMO / "clones").glob(f"{autre}_clone_1.wav"))
        if cl:
            L.append((f"clones/{cl[0].name}", loc, "refuse_*", "clone d'une autre personne (refus attendu, motif indifférent)"))
    if (DEMO / "audio/moi/sonde_reelle.wav").exists():
        L.append(("audio/moi/sonde_reelle.wav", "moi", "accepte", "ta vraie voix"))
        for c in sorted((DEMO / "clones").glob("moi_clone_*.wav")):
            L.append((f"clones/{c.name}", "moi", "refuse_suspect", "clone XTTS de ta voix — le cas le plus parlant"))
    for g in sorted((DEMO / "clones").glob("tts_generique_*.wav")):
        L.append((f"clones/{g.name}", A, "refuse_*", "synthèse vocale générique (voix intégrée, non clonée)"))
    L += [(f"audio/degrade/bruit_10dB.wav", A, "accepte", "même voix, bruit à SNR 10 dB (robustesse)"),
          ("audio/degrade/mp3_32k.mp3", A, "accepte", "même voix, MP3 32 kbit/s"),
          ("audio/degrade/stereo_44k.wav", A, "accepte", "stéréo 44,1 kHz (rééchantillonnage)"),
          ("audio/degrade/rejeu_simule.wav", A, "info:refuse_*", "rejeu simulé — INFORMATIF : LA ne couvre pas le rejeu (limite connue)"),
          ("audio/degrade/silence.wav", A, "erreur:silence", "silence seul"),
          ("audio/degrade/trop_court.wav", A, "erreur:trop_court", "moins d'une seconde"),
          ("audio/degrade/corrompu.wav", A, "erreur:fichier_illisible", "fichier corrompu"),
          (f"audio/{A}/sonde_reelle.wav", "personne_inconnue", "erreur:non_enrole", "identité non enrôlée")]
    with open(DEMO / "cas_de_test.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(L)
    print(f"{len(L)-1} cas écrits dans demo/cas_de_test.csv")


if __name__ == "__main__":
    {"preparer": preparer, "degrader": degrader}[sys.argv[1]]()
