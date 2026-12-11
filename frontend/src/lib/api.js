// Appels à l'API VoiceGuard. Les messages d'erreur viennent du serveur, déjà en français.
async function appeler(url, options) {
  let rep;
  try {
    rep = await fetch(url, options);
  } catch {
    throw new Error("Le serveur VoiceGuard est injoignable. Lancez « bash scripts/lancer_api.sh ».");
  }
  const corps = await rep.json().catch(() => ({}));
  if (!rep.ok) throw new Error(corps.message || corps.detail?.[0]?.msg || "Erreur inattendue.");
  return corps;
}

export const api = {
  etat: () => appeler("/api/etat"),
  locuteurs: () => appeler("/api/locuteurs"),
  supprimer: (nom) => appeler(`/api/locuteurs/${encodeURIComponent(nom)}`, { method: "DELETE" }),
  resultats: () => appeler("/api/resultats"),
  enroler: (nom, fichiers) => {
    const f = new FormData();
    f.append("nom", nom);
    fichiers.forEach((x, i) => f.append("fichiers", x, x.name || `echantillon-${i + 1}.wav`));
    return appeler("/api/enroler", { method: "POST", body: f });
  },
  verifier: (nom, fichier) => {
    const f = new FormData();
    f.append("nom", nom);
    f.append("fichier", fichier, fichier.name || "enregistrement.wav");
    return appeler("/api/verifier", { method: "POST", body: f });
  },
  identifier: (fichier) => {
    const f = new FormData();
    f.append("fichier", fichier, fichier.name || "enregistrement.wav");
    return appeler("/api/identifier", { method: "POST", body: f });
  },
};
