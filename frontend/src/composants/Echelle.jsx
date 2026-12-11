// Échelle de score : barre graduée, repère de seuil, curseur de valeur.
// Les deux zones (rejet / acceptation) sont dessinées de part et d'autre du seuil.
export default function Echelle({ titre, sousTitre, valeur, seuil, min = 0, max = 1, format, ok }) {
  const pos = (v) => `${Math.max(0, Math.min(1, (v - min) / (max - min))) * 100}%`;
  const f = format || ((v) => v.toFixed(2));
  return (
    <div className={"echelle " + (ok ? "ok" : "ko")}>
      <header>
        <div><b>{titre}</b><small>{sousTitre}</small></div>
        <output>{f(valeur)}</output>
      </header>
      <div className="piste" role="meter" aria-valuemin={min} aria-valuemax={max} aria-valuenow={valeur}>
        <div className="zone-rejet" style={{ width: pos(seuil) }} />
        <div className="zone-accept" style={{ left: pos(seuil), right: 0 }} />
        <div className="graduations">{Array.from({ length: 21 }, (_, i) => <i key={i} className={i % 5 === 0 ? "grand" : ""} />)}</div>
        <div className="seuil" style={{ left: pos(seuil) }}><span>seuil {f(seuil)}</span></div>
        <div className="curseur" style={{ left: pos(valeur) }} />
      </div>
      <footer><span>{f(min)}</span><span>{f(max)}</span></footer>
    </div>
  );
}
