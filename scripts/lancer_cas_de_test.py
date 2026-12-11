"""Test d'acceptation : envoie chaque cas de demo/cas_de_test.csv à l'API et compare à la décision attendue.

Usage : python scripts/lancer_cas_de_test.py   (API lancée sur localhost:8000)
Enrôle automatiquement les locuteurs de la démo (demo/audio/<nom>/enrolement_*.wav) s'ils ne le sont pas.
Cas spéciaux : « refuse_* » = n'importe quel refus ; « erreur:code » = erreur métier attendue.
"""
import csv, json, sys, urllib.request, urllib.error, uuid
from pathlib import Path

DEMO = Path(__file__).resolve().parents[1] / "demo"
URL = "http://localhost:8000/api"


def post(chemin, champs, fichiers):
    lim = uuid.uuid4().hex; corps = b""
    for k, v in champs.items():
        corps += f'--{lim}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
    for k, p in fichiers:
        corps += (f'--{lim}\r\nContent-Disposition: form-data; name="{k}"; filename="{Path(p).name}"\r\n'
                  f'Content-Type: application/octet-stream\r\n\r\n').encode() + Path(p).read_bytes() + b"\r\n"
    corps += f"--{lim}--\r\n".encode()
    req = urllib.request.Request(URL + chemin, corps, {"Content-Type": f"multipart/form-data; boundary={lim}"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def main():
    deja = {l["nom"] for l in json.loads(urllib.request.urlopen(URL + "/locuteurs").read())}
    for d in sorted((DEMO / "audio").iterdir()):
        fich = sorted(d.glob("enrolement_*.wav"))
        if d.is_dir() and len(fich) >= 3 and d.name not in deja:
            s, r = post("/enroler", {"nom": d.name}, [("fichiers", f) for f in fich[:5]])
            print(f"enrôlement {d.name}: {s}", r.get("message", ""))
    ok = total = info_ok = info_total = 0
    for l in csv.DictReader(open(DEMO / "cas_de_test.csv", encoding="utf-8")):
        s, r = post("/verifier", {"nom": l["identite_annoncee"]}, [("fichier", DEMO / l["fichier"])])
        attendu = l["decision_attendue"]; informatif = attendu.startswith("info:"); attendu = attendu.removeprefix("info:")
        obtenu = r.get("decision") if s == 200 else "erreur:" + r.get("code", "?")
        reussi = (obtenu == attendu) or (attendu == "refuse_*" and str(obtenu).startswith("refuse"))
        detail = f"cos={r['cosinus']:.2f} réelle={r['p_reelle']:.2f}" if s == 200 else r.get("message", "")
        marque = ("ℹ" if reussi else "ℹ✘") if informatif else ("✔" if reussi else "✘")
        if informatif: info_total += 1; info_ok += reussi
        else: total += 1; ok += reussi
        print(f"{marque} [{l['identite_annoncee']:>17s}] {l['fichier']:40s} attendu {attendu:20s} obtenu {obtenu:22s} {detail}")
    # ---- cas supplémentaires : identification 1:N et erreurs d'enrôlement
    def verif(nom, cond, detail=""):
        nonlocal_total[0] += 1; nonlocal_ok[0] += bool(cond)
        print(f"{'✔' if cond else '✘'} {nom:62s} {detail}")
    nonlocal_total, nonlocal_ok = [0], [0]
    locs = sorted(d.name for d in (DEMO / "audio").iterdir() if d.is_dir() and d.name.startswith("loc"))
    s_, r_ = post("/identifier", {}, [("fichier", DEMO / f"audio/{locs[0]}/sonde_reelle.wav")])
    verif("1:N — locuteur enrôlé reconnu", r_.get("identifie") == locs[0], f"→ {r_.get('identifie')}")
    inconnus = sorted((DEMO.parent / "data/adaptation/reel/test").glob("*.wav"))
    if inconnus:
        s_, r_ = post("/identifier", {}, [("fichier", inconnus[0])])
        verif("1:N — locuteur NON enrôlé → « inconnu »", r_.get("identifie") is None, f"meilleur cos={r_['classement'][0]['cosinus']:.2f}")
    e1 = sorted((DEMO / f"audio/{locs[0]}").glob("enrolement_*.wav")); e2 = sorted((DEMO / f"audio/{locs[1]}").glob("enrolement_*.wav"))
    s_, r_ = post("/enroler", {"nom": "test_court"}, [("fichiers", f) for f in e1[:2]])
    verif("enrôlement avec 2 fichiers → refusé", r_.get("code") == "pas_assez", r_.get("message", ""))
    s_, r_ = post("/enroler", {"nom": "test_melange"}, [("fichiers", e1[0]), ("fichiers", e1[1]), ("fichiers", e2[0])])
    verif("enrôlement de deux personnes mélangées → refusé", r_.get("code") == "incoherent", r_.get("message", ""))
    ok += nonlocal_ok[0]; total += nonlocal_total[0]
    print(f"\n{ok}/{total} cas conformes (+ {info_ok}/{info_total} informatifs : limites connues)")
    sys.exit(0 if ok == total else 1)


if __name__ == "__main__":
    main()
