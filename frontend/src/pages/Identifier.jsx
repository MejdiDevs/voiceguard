import { useState } from "react";
import { api } from "../lib/api.js";
import Capture from "../composants/Capture.jsx";
import Visuel from "../composants/Visuel.jsx";

export default function Identifier() {
  const [fichier, setFichier] = useState(null);
  const [res, setRes] = useState(null);
  const [erreur, setErreur] = useState("");
  const [charge, setCharge] = useState(false);

  async function lancer() {
    setCharge(true); setErreur(""); setRes(null);
    try { setRes(await api.identifier(fichier)); } catch (e) { setErreur(e.message); }
    setCharge(false);
  }
  const max = res ? Math.max(1, ...res.classement.map((c) => c.cosinus)) : 1;

  return (
    <>
      <header className="entete">
        <p className="rubrique">03 — Identification 1 contre N</p>
        <h1>Qui parle ? <em>Personne de connu</em> est aussi une réponse.</h1>
        <p className="chapeau">La voix est comparée à toutes les empreintes. Sous le seuil, le système répond « inconnu » plutôt que de désigner la personne la plus proche.</p>
      </header>
      <section className="carte">
        <Capture fichier={fichier} surFichier={(f) => { setFichier(f); setRes(null); }} />
        <button className="btn grand plein" disabled={!fichier || charge} onClick={lancer}>
          {charge ? "Comparaison…" : "Identifier"}
        </button>
      </section>
      {erreur && <div className="erreur-bloc" role="alert">{erreur}</div>}
      {res && (
        <div className="resultat">
          <section className={"verdict " + (res.identifie ? "ok" : "alerte")}>
            <div className="tampon">{res.identifie ? "IDENTIFIÉ" : "INCONNU"}</div>
            <h2>{res.identifie || "Locuteur inconnu"}</h2>
            <p>{res.identifie
              ? `Le plus proche : ${res.meilleur}, au-dessus du seuil de ${res.seuil_locuteur.toFixed(2)}.`
              : `Le plus proche (${res.meilleur}) reste sous le seuil de ${res.seuil_locuteur.toFixed(2)}.`}
              {!res.voix_ok && " Attention : la voix semble synthétique."}</p>
          </section>
          <section className="carte">
            <h3>Classement par similarité</h3>
            <ol className="classement">
              {res.classement.map((c) => (
                <li key={c.nom} className={c.cosinus >= res.seuil_locuteur ? "au-dessus" : ""}>
                  <span>{c.nom}</span>
                  <div className="barre"><i style={{ width: `${Math.max(0, c.cosinus) / max * 100}%` }} />
                    <u style={{ left: `${res.seuil_locuteur / max * 100}%` }} /></div>
                  <output>{c.cosinus.toFixed(3)}</output>
                </li>
              ))}
            </ol>
          </section>
          <Visuel visuel={res.visuel} />
        </div>
      )}
    </>
  );
}
