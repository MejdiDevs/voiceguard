const MOTS = {
  accepte: { mot: "Accès accordé", tag: "ACCEPTÉ", classe: "ok" },
  refuse_locuteur: { mot: "Mauvais locuteur", tag: "REFUSÉ", classe: "ko" },
  refuse_suspect: { mot: "Voix suspecte", tag: "REFUSÉ", classe: "alerte" },
};

export default function Verdict({ decision, raison, latence }) {
  const m = MOTS[decision];
  return (
    <section className={"verdict " + m.classe} aria-live="polite">
      <div className="tampon">{m.tag}</div>
      <h2>{m.mot}</h2>
      <p>{raison}</p>
      {latence != null && <small>Décision rendue en {latence.toFixed(2)} s</small>}
    </section>
  );
}
