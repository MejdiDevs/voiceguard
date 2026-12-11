import { useEffect, useState } from "react";
import { api } from "./lib/api.js";
import Verifier from "./pages/Verifier.jsx";
import Enroler from "./pages/Enroler.jsx";
import Identifier from "./pages/Identifier.jsx";
import Evaluation from "./pages/Evaluation.jsx";

const PAGES = [
  { id: "verifier", num: "01", titre: "Vérifier", sous: "Une voix, une identité" },
  { id: "enroler", num: "02", titre: "Enrôler", sous: "Créer une empreinte" },
  { id: "identifier", num: "03", titre: "Identifier", sous: "Parmi les enrôlés" },
  { id: "evaluation", num: "04", titre: "Évaluation", sous: "EER, courbes DET" },
];

export default function App() {
  const [page, setPage] = useState(() => location.hash.slice(1) || "verifier");
  const [etat, setEtat] = useState(null);
  const [locuteurs, setLocuteurs] = useState([]);

  const rafraichir = () => {
    api.etat().then(setEtat).catch(() => setEtat(false));
    api.locuteurs().then(setLocuteurs).catch(() => setLocuteurs([]));
  };
  useEffect(rafraichir, []);
  useEffect(() => { location.hash = page; }, [page]);

  return (
    <div className="cadre">
      <aside className="rail">
        <div className="marque">
          <svg viewBox="0 0 32 32" width="30" height="30" aria-hidden="true">
            <g fill="currentColor">
              <rect x="5" y="13" width="3.4" height="6" rx="1.7" />
              <rect x="11" y="8" width="3.4" height="16" rx="1.7" />
              <rect x="17" y="11" width="3.4" height="10" rx="1.7" />
              <rect x="23" y="5" width="3.4" height="22" rx="1.7" />
            </g>
          </svg>
          <div>
            <b>VoiceGuard</b>
            <span>Laboratoire d'authentification vocale</span>
          </div>
        </div>
        <nav>
          {PAGES.map((p) => (
            <button key={p.id} className={page === p.id ? "actif" : ""} onClick={() => setPage(p.id)}>
              <i>{p.num}</i>
              <span><b>{p.titre}</b><small>{p.sous}</small></span>
            </button>
          ))}
        </nav>
        <div className="pied-rail">
          <div className={"voyant " + (etat ? "ok" : etat === false ? "ko" : "")}>
            {etat ? "Serveur en ligne" : etat === false ? "Serveur hors ligne" : "Connexion…"}
          </div>
          {etat && (
            <dl>
              <dt>Latence 5 s</dt><dd>{etat.latence_5s_s.toFixed(2)} s</dd>
              <dt>Empreintes</dt><dd>{etat.nb_locuteurs}</dd>
              <dt>Anti-spoofing</dt><dd>{etat.modele_antispoof_charge ? "entraîné" : "non entraîné"}</dd>
            </dl>
          )}
          <p>Traitement 100 % local. Aucune voix n'est conservée, seules les empreintes le sont.</p>
        </div>
      </aside>
      <main className="scene">
        {etat && !etat.modele_antispoof_charge && (
          <div className="bandeau-alerte">
            Le détecteur de voix synthétiques n'est pas encore entraîné : son score est sans valeur.
            Lancez <code>scripts/entrainer_lcnn.py</code>.
          </div>
        )}
        {page === "verifier" && <Verifier locuteurs={locuteurs} />}
        {page === "enroler" && <Enroler locuteurs={locuteurs} surChangement={rafraichir} />}
        {page === "identifier" && <Identifier />}
        {page === "evaluation" && <Evaluation />}
      </main>
    </div>
  );
}
