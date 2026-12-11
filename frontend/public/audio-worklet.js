// Capture PCM brute (sans codec) depuis le micro : renvoie des blocs Float32 au thread principal.
class CapturePCM extends AudioWorkletProcessor {
  process(entrees) {
    const canal = entrees[0][0];
    if (canal) this.port.postMessage(canal.slice(0));
    return true;
  }
}
registerProcessor("capture-pcm", CapturePCM);
