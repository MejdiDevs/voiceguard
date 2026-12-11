import { useRef, useState } from "react";
import { demarrerEnregistrement } from "../lib/audio.js";

// Zone de capture : micro (PCM brut) ou dépôt de fichier. Renvoie un File via surFichier.
export default function Capture({ fichier, surFichier, compact = false }) {
  const [enCours, setEnCours] = useState(false);
  const [niveau, setNiveau] = useState(0);
  const [duree, setDuree] = useState(0);
  const [erreur, setErreur] = useState("");
  const rec = useRef(null);
  const minuteur = useRef(null);
  const entree = useRef(null);
  const [survol, setSurvol] = useState(false);

  async function demarrer() {
    setErreur("");
    try {
      rec.current = await demarrerEnregistrement(setNiveau);
      setEnCours(true); setDuree(0);
      minuteur.current = setInterval(() => setDuree((d) => d + 0.1), 100);
    } catch {
      setErreur("Micro inaccessible : autorisez-le dans le navigateur.");
    }
  }
  function arreter() {
    clearInterval(minuteur.current);
    const f = rec.current.arreter();
    setEnCours(false); setNiveau(0);
    surFichier(f);
  }
  const barres = Array.from({ length: 24 }, (_, i) => {
    const h = enCours ? Math.min(1, niveau * 9 * (0.45 + 0.55 * Math.abs(Math.sin(i * 1.7 + duree * 6)))) : 0.08;
    return <span key={i} style={{ height: `${6 + h * 34}px` }} />;
  });

  return (
    <div
      className={"capture" + (survol ? " survol" : "") + (compact ? " compact" : "")}
      onDragOver={(e) => { e.preventDefault(); setSurvol(true); }}
      onDragLeave={() => setSurvol(false)}
      onDrop={(e) => {
        e.preventDefault(); setSurvol(false);
        if (e.dataTransfer.files[0]) surFichier(e.dataTransfer.files[0]);
      }}
    >
      <div className={"niveau" + (enCours ? " vif" : "")} aria-hidden="true">{barres}</div>
      <div className="capture-texte">
        {enCours ? (
          <b className="chrono">{duree.toFixed(1)} s</b>
        ) : fichier ? (
          <>
            <b className="nom-fichier">{fichier.name}</b>
            <small>{(fichier.size / 1024).toFixed(0)} Ko · prêt</small>
          </>
        ) : (
          <>
            <b>Déposez un fichier</b>
            <small>WAV, MP3, FLAC, OGG — ou enregistrez</small>
          </>
        )}
      </div>
      <div className="capture-actions">
        {enCours ? (
          <button className="btn plein rec" onClick={arreter}>Arrêter</button>
        ) : (
          <button className="btn rec" onClick={demarrer}><i className="pastille" />Micro</button>
        )}
        <button className="btn" onClick={() => entree.current.click()} disabled={enCours}>Fichier</button>
        <input ref={entree} type="file" accept="audio/*,.wav,.mp3,.flac,.ogg,.m4a" hidden
               onChange={(e) => { if (e.target.files[0]) surFichier(e.target.files[0]); e.target.value = ""; }} />
      </div>
      {erreur && <p className="erreur-ligne">{erreur}</p>}
    </div>
  );
}
