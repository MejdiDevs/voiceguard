import { useState } from "react";
import { api } from "../lib/api.js";
import Capture from "../composants/Capture.jsx";

const PHRASES = [
  "Aujourd'hui, la voix est un moyen d'authentification parmi d'autres.",
  "Mon nom est ma signature, ma voix est mon empreinte.",
  "Le renard brun saute par-dessus le chien paresseux.",
  "Quatre-vingt-dix-sept, soixante-quatre, trente et un.",
  "Il fait beau ce matin, je vais boire un café sur la terrasse.",
];

export default function Enroler({ locuteurs, surChangement }) {
  const [nom, setNom] = useState("");
  const [fichiers, setFichiers] = useState([null, null, null]);
  const [msg, setMsg] = useState(null);
  const [charge, setCharge] = useState(false);
  const remplis = fichiers.filter(Boolean);

  const maj = (i, f) => setFichiers((a) => a.map((x, k) => (k === i ? f : x)));
  async function envoyer() {
    setCharge(true); setMsg(null);
    try {
      const r = await api.enroler(nom, remplis);
      setMsg({ ok: true, texte: `Empreinte de « ${r.nom} » créée à partir de ${r.n} enregistrements.` });
      setNom(""); setFichiers([null, null, null]); surChangement();
    } catch (e) { setMsg({ ok: false, texte: e.message }); }
    setCharge(false);
  }

  return (
    <>
      <header className="entete">
        <p className="rubrique">02 — Enrôlement</p>
        <h1>Créer l'<em>empreinte vocale</em> d'une personne.</h1>
        <p className="chapeau">Trois à cinq enregistrements de quelques secondes, dans un endroit calme. Seule l'empreinte (192 nombres) est conservée : l'audio est oublié.</p>
      </header>
      <div className="grille-enrolement">
        <section className="carte">
          <h3><i>1</i>Nom du locuteur</h3>
          <input className="champ" value={nom} onChange={(e) => setNom(e.target.value)} placeholder="ex. Mejdi" maxLength={40} />
          <h3 style={{ marginTop: 28 }}><i>2</i>Enregistrements ({remplis.length}/5)</h3>
          <div className="liste-prises">
            {fichiers.map((f, i) => (
              <div key={i} className="prise">
                <div className="prise-tete"><b>Prise {i + 1}</b><small>« {PHRASES[i % PHRASES.length]} »</small></div>
                <Capture compact fichier={f} surFichier={(x) => maj(i, x)} />
              </div>
            ))}
          </div>
          {fichiers.length < 5 && (
            <button className="btn" onClick={() => setFichiers((a) => [...a, null])}>+ Ajouter une prise</button>
          )}
          <button className="btn grand plein" disabled={!nom.trim() || remplis.length < 3 || charge} onClick={envoyer}>
            {charge ? "Calcul de l'empreinte…" : "Créer l'empreinte"}
          </button>
          {msg && <div className={msg.ok ? "info-ok" : "erreur-bloc"} role="status">{msg.texte}</div>}
        </section>
        <aside className="carte">
          <h3>Locuteurs enrôlés</h3>
          {locuteurs.length === 0 && <p className="vide">Personne pour l'instant.</p>}
          <ul className="registre">
            {locuteurs.map((l) => (
              <li key={l.nom}>
                <span className="avatar">{l.nom.slice(0, 1).toUpperCase()}</span>
                <div><b>{l.nom}</b><small>{l.n} prises · {l.date.replace("T", " ")}</small></div>
                <button className="lien" onClick={() => api.supprimer(l.nom).then(surChangement)}>Supprimer</button>
              </li>
            ))}
          </ul>
        </aside>
      </div>
    </>
  );
}
