import { useEffect, useState } from "react";
import { api } from "../lib/api.js";

// Courbe DET en échelle probit, tracée en SVG à partir de points (far, frr) fournis par le script d'évaluation.
const probit = (p) => {
  p = Math.min(0.999, Math.max(0.001, p));
  // approximation d'Acklam, suffisante pour l'affichage
  const a = [-39.696830, 220.946098, -275.928510, 138.357751, -30.664798, 2.506628];
  const b = [-54.476098, 161.585836, -155.698979, 66.801311, -13.280681];
  const c = [-0.007784894, -0.322396458, -2.400758277, -2.549732539, 4.374664141, 2.938163982];
  const d = [0.007784695, 0.322467129, 2.445134137, 3.754408661];
  const bas = 0.02425;
  let q, r;
  if (p < bas) { q = Math.sqrt(-2 * Math.log(p)); return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1); }
  if (p > 1 - bas) { q = Math.sqrt(-2 * Math.log(1 - p)); return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1); }
  q = p - 0.5; r = q * q;
  return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1);
};
const TICKS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4];

function DET({ courbes }) {
  const L = 440, H = 360, m = 44;
  const lo = probit(0.004), hi = probit(0.5);
  const X = (v) => m + ((probit(v) - lo) / (hi - lo)) * (L - m - 12);
  const Y = (v) => H - m - ((probit(v) - lo) / (hi - lo)) * (H - m - 12);
  const couleurs = ["#ff5a1f", "#15130f", "#1f6b4a", "#7a6a3a"];
  return (
    <svg viewBox={`0 0 ${L} ${H}`} className="det" role="img" aria-label="Courbes DET">
      {TICKS.map((t) => (
        <g key={t}>
          <line x1={X(t)} x2={X(t)} y1={12} y2={H - m} className="grille" />
          <line x1={m} x2={L - 12} y1={Y(t)} y2={Y(t)} className="grille" />
          <text x={X(t)} y={H - m + 16} textAnchor="middle">{t * 100}</text>
          <text x={m - 8} y={Y(t) + 4} textAnchor="end">{t * 100}</text>
        </g>
      ))}
      <line x1={X(0.004)} y1={Y(0.004)} x2={X(0.5)} y2={Y(0.5)} className="diag" />
      <text x={L / 2} y={H - 6} textAnchor="middle" className="axe">Taux de fausses acceptations (%)</text>
      <text transform={`rotate(-90) translate(${-H / 2} 12)`} textAnchor="middle" className="axe">Taux de faux rejets (%)</text>
      {courbes.map((c, i) => (
        <polyline key={c.nom} fill="none" stroke={couleurs[i % 4]} strokeWidth="2.2"
          points={c.far.map((f, k) => `${X(f)},${Y(c.frr[k])}`).join(" ")} />
      ))}
    </svg>
  );
}

export default function Evaluation() {
  const [r, setR] = useState(null);
  const [erreur, setErreur] = useState("");
  useEffect(() => { api.resultats().then(setR).catch((e) => setErreur(e.message)); }, []);

  return (
    <>
      <header className="entete">
        <p className="rubrique">04 — Évaluation</p>
        <h1>Ce que le système vaut, <em>mesuré</em>.</h1>
        <p className="chapeau">EER : taux d'erreur au seuil où fausses acceptations et faux rejets s'égalent. Plus il est bas, meilleur est le module.</p>
      </header>
      {erreur && <div className="erreur-bloc">{erreur}</div>}
      {r && (
        <>
          <div className="cartouches">
            {r.modules.map((m) => (
              <article key={m.nom} className={"cartouche " + (m.cible_atteinte ? "ok" : "")}>
                <small>{m.nom}</small>
                <b>{(m.eer * 100).toFixed(2)}<span>%</span></b>
                <p>EER · {m.jeu} · cible {m.cible}</p>
              </article>
            ))}
          </div>
          <div className="grille-2">
            <section className="carte"><h3>Courbes DET</h3><DET courbes={r.det} /></section>
            <section className="carte">
              <h3>Taux d'acceptation des attaques</h3>
              {r.attaques.map((a) => (
                <div key={a.nom} className="ligne-attaque">
                  <span>{a.nom}</span>
                  <div className="barre"><i style={{ width: `${a.sans * 100}%` }} className="avant" /></div>
                  <output>{(a.sans * 100).toFixed(1)} % sans détecteur</output>
                  <div className="barre"><i style={{ width: `${a.avec * 100}%` }} className="apres" /></div>
                  <output>{(a.avec * 100).toFixed(1)} % avec détecteur</output>
                </div>
              ))}
            </section>
          </div>
        </>
      )}
    </>
  );
}
