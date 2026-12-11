import { useState } from "react";
import { api } from "../lib/api.js";
import Capture from "../composants/Capture.jsx";
import Visuel from "../composants/Visuel.jsx";
import Echelle from "../composants/Echelle.jsx";
import Verdict from "../composants/Verdict.jsx";

export default function Verifier({ locuteurs }) {
  const [nom, setNom] = useState("");
  const [fichier, setFichier] = useState(null);
  const [res, setRes] = useState(null);
  const [erreur, setErreur] = useState("");
  const [charge, setCharge] = useState(false);
  const choisi = nom || locuteurs[0]?.nom || "";

  async function lancer() {
    setCharge(true); setErreur(""); setRes(null);
    try { setRes(await api.verifier(choisi, fichier)); }
    catch (e) { setErreur(e.message); }
    setCharge(false);
  }

  return (
    <>
      <header className="entete">
        <p className="rubrique">01 — Vérification</p>
        <h1>Cette voix est-elle <em>bien</em> celle de la personne annoncée, et est-elle <em>réelle</em> ?</h1>
      </header>

      <div className="grille-2">
        <section className="carte">
          <h3><i>A</i>Identité annoncée</h3>
          {locuteurs.length === 0 ? (
            <p className="vide">Aucun locuteur enrôlé. Commencez par l'onglet « Enrôler ».</p>
          ) : (
            <div className="choix-locuteur">
              {locuteurs.map((l) => (
                <button key={l.nom} className={choisi === l.nom ? "actif" : ""} onClick={() => setNom(l.nom)}>
                  <span className="avatar">{l.nom.slice(0, 1).toUpperCase()}</span>{l.nom}
                </button>
              ))}
            </div>
          )}
        </section>
        <section className="carte">
          <h3><i>B</i>Enregistrement à analyser</h3>
          <Capture fichier={fichier} surFichier={(f) => { setFichier(f); setRes(null); setErreur(""); }} />
          <button className="btn grand plein" disabled={!fichier || !choisi || charge} onClick={lancer}>
            {charge ? "Analyse en cours…" : "Lancer l'analyse"}
          </button>
        </section>
      </div>

      {erreur && <div className="erreur-bloc" role="alert">{erreur}</div>}

      {res && (
        <div className="resultat">
          <Verdict decision={res.decision} raison={res.raison} latence={res.latence_s} />
          <div className="echelles">
            <Echelle titre="Module A · Vérification" sousTitre="Similarité cosinus avec l'empreinte de l'enrôlement"
                     valeur={res.cosinus} seuil={res.seuil_locuteur} min={-0.2} max={1} ok={res.locuteur_ok} />
            <Echelle titre="Module B · Anti-spoofing" sousTitre="Probabilité que la voix soit réelle"
                     valeur={res.p_reelle} seuil={res.seuil_spoof} min={0} max={1} ok={res.voix_ok}
                     format={(v) => (v * 100).toFixed(0) + " %"} />
          </div>
          <Visuel visuel={res.visuel} duree={res.duree_parole_s} />
        </div>
      )}
    </>
  );
}
