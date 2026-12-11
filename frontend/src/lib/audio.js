// Enregistrement micro en PCM brut (AudioWorklet) → fichier WAV 16 bits.
// On évite MediaRecorder : il passerait par un codec avec perte (opus) qui fausserait l'anti-spoofing.

function encoderWav(blocs, frequence) {
  const n = blocs.reduce((s, b) => s + b.length, 0);
  const tampon = new ArrayBuffer(44 + n * 2);
  const v = new DataView(tampon);
  const ecrire = (o, t) => [...t].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  ecrire(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); ecrire(8, "WAVEfmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, frequence, true); v.setUint32(28, frequence * 2, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true); ecrire(36, "data"); v.setUint32(40, n * 2, true);
  let o = 44;
  for (const b of blocs) for (const s of b) {
    v.setInt16(o, Math.max(-1, Math.min(1, s)) * 0x7fff, true); o += 2;
  }
  return new Blob([tampon], { type: "audio/wav" });
}

export async function demarrerEnregistrement(surNiveau) {
  const flux = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
  });
  const ctx = new AudioContext();
  await ctx.audioWorklet.addModule("/audio-worklet.js");
  const source = ctx.createMediaStreamSource(flux);
  const noeud = new AudioWorkletNode(ctx, "capture-pcm");
  const blocs = [];
  noeud.port.onmessage = (e) => {
    blocs.push(e.data);
    let s = 0; for (const x of e.data) s += x * x;
    surNiveau?.(Math.sqrt(s / e.data.length));
  };
  source.connect(noeud);
  return {
    arreter() {
      flux.getTracks().forEach((t) => t.stop());
      source.disconnect(); noeud.disconnect();
      const f = ctx.sampleRate;
      ctx.close();
      const fichier = encoderWav(blocs, f);
      return new File([fichier], `micro-${Date.now()}.wav`, { type: "audio/wav" });
    },
  };
}
