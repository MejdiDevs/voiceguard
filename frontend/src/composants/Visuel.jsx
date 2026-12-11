import { useEffect, useRef } from "react";

// Palette du spectrogramme : encre → brun → orange signal → crème (lisible sur papier, sans arc-en-ciel)
const STOPS = [[0, [21, 19, 15]], [0.35, [92, 40, 20]], [0.7, [255, 90, 31]], [1, [255, 240, 214]]];
function couleur(t) {
  for (let i = 1; i < STOPS.length; i++) {
    if (t <= STOPS[i][0]) {
      const [t0, c0] = STOPS[i - 1], [t1, c1] = STOPS[i];
      const u = (t - t0) / (t1 - t0);
      return c0.map((v, k) => Math.round(v + (c1[k] - v) * u));
    }
  }
  return STOPS.at(-1)[1];
}

export default function Visuel({ visuel, duree }) {
  const ref = useRef(null);
  useEffect(() => {
    if (!visuel) return;
    const m = visuel.spectrogramme; // [mels][colonnes], 0..255, bas = graves
    const h = m.length, l = m[0].length;
    const c = ref.current, ctx = c.getContext("2d");
    c.width = l; c.height = h;
    const img = ctx.createImageData(l, h);
    for (let y = 0; y < h; y++) for (let x = 0; x < l; x++) {
      const [r, g, b] = couleur(m[h - 1 - y][x] / 255);
      const o = (y * l + x) * 4;
      img.data[o] = r; img.data[o + 1] = g; img.data[o + 2] = b; img.data[o + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [visuel]);
  if (!visuel) return null;
  const onde = visuel.onde, n = onde.length;
  return (
    <figure className="visuel">
      <svg viewBox={`0 0 ${n} 40`} preserveAspectRatio="none" className="onde" role="img"
           aria-label="Forme d'onde de l'enregistrement">
        {onde.map((a, i) => (
          <rect key={i} x={i + 0.15} width="0.7" y={20 - a * 19} height={Math.max(0.6, a * 38)} />
        ))}
      </svg>
      <canvas ref={ref} className="spectro" aria-label="Spectrogramme log-Mel" />
      <figcaption>
        <span>Forme d'onde et spectrogramme log-Mel · parole utile {duree?.toFixed(1)} s</span>
        <span>0 → 8 kHz</span>
      </figcaption>
    </figure>
  );
}
