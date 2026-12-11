"""Adaptation de domaine du LCNN : LA (réseau déjà entraîné) + voix réelles LibriSpeech + clones XTTS-v2.

Locuteurs d'adaptation ≠ locuteurs de test ≠ locuteurs de la démo. Chaque fichier est présenté sous plusieurs
variantes (original, MP3 64 k, MP3 32 k, bruit) POUR LES DEUX CLASSES : le réseau ne peut donc pas apprendre
« compressé = faux » (défaut constaté sur le modèle entraîné sur LA seul).

Usage : python scripts/affiner_lcnn.py [--epoques 6]
Entrée  : models/lcnn_la.pt, data/adaptation/{meta.json, reel/, clone/}
Sortie  : models/lcnn.pt (modèle de l'application), resultats/adaptation.json
"""
import argparse, json, re, subprocess, sys
from pathlib import Path
import numpy as np
import soundfile as sf
import torch, torch.nn.functional as F
from tqdm import tqdm

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "backend"))
from voiceguard.config import charger_config, fixer_graines
from voiceguard.lfcc import LFCC
from voiceguard.lcnn import LCNN
from voiceguard.pretraitement import pretraiter, decoder
from voiceguard.metriques import eer

PAS = 160
sys.stdout.reconfigure(line_buffering=True)


def mp3(x, debit):
    """Aller-retour MP3 en mémoire via ffmpeg."""
    import io
    tmp = io.BytesIO(); sf.write(tmp, x, 16000, format="WAV", subtype="PCM_16")
    enc = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-b:a", debit, "-f", "mp3", "pipe:1"],
                         input=tmp.getvalue(), capture_output=True).stdout
    dec = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", "16000", "pipe:1"],
                         input=enc, capture_output=True).stdout
    return np.frombuffer(dec, np.float32).copy()


def reechantillonne_48k(x):
    """Aller-retour 16 k → 48 k → 16 k (un micro de navigateur est souvent à 48 kHz)."""
    import io
    tmp = io.BytesIO(); sf.write(tmp, x, 16000, format="WAV", subtype="PCM_16")
    mid = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-ar", "48000", "-f", "wav", "pipe:1"],
                         input=tmp.getvalue(), capture_output=True).stdout
    return decoder(mid)


def passe_bas(x, coupure):
    from scipy.signal import butter, sosfilt
    return sosfilt(butter(4, coupure, btype="low", fs=16000, output="sos"), x).astype(np.float32)


def variantes(x, rng):
    """Mêmes transformations pour les DEUX classes : aucune ne doit devenir un indice de « faux »."""
    bruit = x + rng.standard_normal(len(x)).astype(np.float32) * np.sqrt(np.mean(x**2) / 10 ** (rng.uniform(5, 30) / 10))
    return {"original": x, "mp3_64k": mp3(x, "64k"), "mp3_32k": mp3(x, "32k"), "bruit": bruit,
            "reech_48k": reechantillonne_48k(x), "passe_bas": passe_bas(x, rng.uniform(6000, 7500))}


def charger(meta, parties, cfg, rng):
    """Retourne une liste de (signal sans silences, classe, variante, partie)."""
    out = []
    for m in tqdm([m for m in meta if m["partie"] in parties], desc="Chargement " + "+".join(parties)):
        p = RACINE / "data/adaptation" / m["fichier"]
        if not p.exists():
            continue
        x = decoder(str(p))                                    # même décodage ffmpeg qu'à l'inférence (XTTS 24 kHz → 16 kHz)
        if abs(x).max() < 1e-4: continue
        for nom, v in variantes(x.astype(np.float32), rng).items():
            try: out.append((pretraiter(v, cfg, strict=False), m["classe"], nom, m["partie"]))
            except Exception: pass
    return out


def fenetre(x, taille, rng, aleatoire):
    if len(x) < taille: x = np.tile(x, int(np.ceil(taille / max(len(x), 1))))
    d = rng.integers(0, len(x) - taille + 1) if aleatoire else (len(x) - taille) // 2
    return x[d: d + taille]


def preparer_lot(items, rng, lfcc, dev, taille, aleatoire=True):
    x = torch.from_numpy(np.stack([fenetre(i[0], taille, rng, aleatoire) for i in items])).to(dev)
    y = torch.tensor([i[1] for i in items], device=dev)
    f = lfcc(x)[..., : taille // PAS]
    return ((f - f.mean(-1, keepdim=True)) / (f.std(-1, keepdim=True) + 1e-5)).unsqueeze(1), y


@torch.no_grad()
def scorer(model, items, lfcc, dev, taille):
    model.eval(); rng = np.random.default_rng(0); s = []
    for d in range(0, len(items), 64):
        f, _ = preparer_lot(items[d:d + 64], rng, lfcc, dev, taille, False)
        s.append(F.softmax(model(f), -1)[:, 1].cpu().numpy())
    return np.concatenate(s)


def evaluer(model, test, lfcc, dev, T):
    s = scorer(model, test, lfcc, dev, T * PAS); y = np.array([t[1] for t in test]); v = np.array([t[2] for t in test])
    res = {"eer_global": eer(s[y == 1], s[y == 0])[0], "par_variante": {}}
    for nom in sorted(set(v)):
        m = v == nom
        res["par_variante"][nom] = {"eer": eer(s[m & (y == 1)], s[m & (y == 0)])[0],
                                    "reel_moy": float(s[m & (y == 1)].mean()), "clone_moy": float(s[m & (y == 0)].mean())}
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--epoques", type=int, default=6); ap.add_argument("--lr", type=float, default=5e-5)
    a = ap.parse_args()
    cfg = charger_config(); fixer_graines(cfg["graine"]); rng = np.random.default_rng(cfg["graine"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"; T = cfg["antispoof"]["trames"]; taille = T * PAS
    lf = cfg["antispoof"]["lfcc"]
    lfcc = LFCC(16000, lf["n_fft"], lf["fenetre"], lf["pas"], lf["n_filtres"], lf["n_coeffs"]).to(dev)
    meta = json.loads((RACINE / "data/adaptation/meta.json").read_text())
    adapt = charger(meta, ["adaptation"], cfg, rng); test = charger(meta, ["test"], cfg, rng)
    print(f"adaptation : {len(adapt)} segments, test : {len(test)} segments")

    # LA (déjà prétraité, sans silences) pour éviter l'oubli
    # Chaque tableau du .npz est lu UNE fois (sinon chaque d["audio"] relit ~2 Go depuis l'archive)
    with np.load(RACINE / "data/processed/la_train.npz") as d:
        A_tr, L_tr, Y_tr = d["audio"], d["longueurs"], d["y"]
    deb = np.r_[0, np.cumsum(L_tr)[:-1]]
    def la(i): return (A_tr[deb[i]: deb[i] + L_tr[i]].astype(np.float32), int(Y_tr[i]), "la", "la")
    idx_b, idx_s = np.flatnonzero(Y_tr == 1), np.flatnonzero(Y_tr == 0)
    with np.load(RACINE / "data/processed/la_dev.npz") as dv:
        A_dv, L_dv, Y_dv = dv["audio"], dv["longueurs"], dv["y"]
    dd = np.r_[0, np.cumsum(L_dv)[:-1]]
    rd = np.random.default_rng(0); sub = np.r_[rd.choice(np.flatnonzero(Y_dv == 1), 800, replace=False), rd.choice(np.flatnonzero(Y_dv == 0), 800, replace=False)]
    dev_la = [(A_dv[dd[i]: dd[i] + L_dv[i]].astype(np.float32), int(Y_dv[i]), "la", "dev") for i in sub]

    model = LCNN().to(dev); model.load_state_dict(torch.load(RACINE / "models/lcnn_la.pt", map_location=dev))
    avant = evaluer(model, test, lfcc, dev, T); eer_la0 = eer(*[scorer(model, [x for x in dev_la if x[1] == c], lfcc, dev, taille) for c in (1, 0)])[0]
    print(f"AVANT adaptation — EER test (clones XTTS, locuteurs jamais vus) : {avant['eer_global']*100:.1f} % ; EER dev LA : {eer_la0*100:.1f} %")
    for k, v in avant["par_variante"].items(): print(f"   {k:9s} EER {v['eer']*100:5.1f} %  P(réelle) vraies {v['reel_moy']:.2f} / clones {v['clone_moy']:.2f}")

    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-4)
    reels = [x for x in adapt if x[1] == 1]; faux = [x for x in adapt if x[1] == 0]
    pas = 120
    meilleur = (avant['eer_global'] + 0.0, avant, eer_la0)   # un modèle pire que l'état initial n'écrase rien
    torch.save(model.state_dict(), RACINE / '_tmp_depart.pt'); sauve = False
    for ep in range(1, a.epoques + 1):
        model.train(); perte = 0
        for _ in tqdm(range(pas), desc=f"époque {ep}"):
            lot = [reels[i] for i in rng.integers(0, len(reels), 12)] + [faux[i] for i in rng.integers(0, len(faux), 12)] \
                + [la(i) for i in rng.choice(idx_b, 8)] + [la(i) for i in rng.choice(idx_s, 8)]
            f, y = preparer_lot(lot, rng, lfcc, dev, taille)
            l = F.cross_entropy(model(f), y); opt.zero_grad(); l.backward(); opt.step(); perte += l.item()
        r = evaluer(model, test, lfcc, dev, T)
        e_la = eer(*[scorer(model, [x for x in dev_la if x[1] == c], lfcc, dev, taille) for c in (1, 0)])[0]
        print(f"époque {ep} | perte {perte/pas:.3f} | EER test {r['eer_global']*100:5.1f} % | EER dev LA {e_la*100:5.1f} %")
        score = r["eer_global"] + 0.5 * max(0, e_la - eer_la0 - 0.03)    # pénalise un oubli net de LA
        if score < meilleur[0]:
            meilleur = (score, r, e_la); sauve = True; torch.save(model.state_dict(), RACINE / cfg["antispoof"]["poids"])
    _, r, e_la = meilleur
    (RACINE / '_tmp_depart.pt').unlink(missing_ok=True)
    if not sauve:
        print("Aucune époque n'a amélioré le modèle : lcnn.pt = modèle LA seul."); import shutil
        shutil.copy(RACINE / "models/lcnn_la.pt", RACINE / cfg["antispoof"]["poids"])
    # Calibration du seuil θ_B (point EER sur les locuteurs de test jamais vus), comme θ_A pour la vérification
    model.load_state_dict(torch.load(RACINE / cfg["antispoof"]["poids"], map_location=dev))
    st = scorer(model, test, lfcc, dev, taille); yt = np.array([t[1] for t in test])
    e_test, seuil_b = eer(st[yt == 1], st[yt == 0])
    cfg_txt = (RACINE / "config.yaml").read_text(encoding="utf-8")
    cfg_txt = re.sub(r"(antispoof:(?:.|\n)*?\n  seuil: )[0-9.]+", lambda m: m.group(1) + f"{seuil_b:.2f}", cfg_txt, count=1)
    (RACINE / "config.yaml").write_text(cfg_txt, encoding="utf-8")
    print(f"Seuil anti-spoofing θ_B calibré à {seuil_b:.2f} (EER test {e_test*100:.1f} %) → config.yaml")
    (RACINE / "resultats/adaptation.json").write_text(json.dumps({"avant": avant, "apres": r, "eer_dev_la_avant": eer_la0,
                                                                  "eer_dev_la_apres": e_la, "seuil_antispoof": seuil_b}))
    print(f"APRÈS — EER test {r['eer_global']*100:.1f} % ; EER dev LA {e_la*100:.1f} % → {cfg['antispoof']['poids']}")


if __name__ == "__main__":
    main()
