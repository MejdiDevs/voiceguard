"""Fusion des deux décisions (BF6) : accès accordé seulement si locuteur reconnu ET voix authentique."""


def decider(cosinus: float, p_reelle: float, seuil_locuteur: float, seuil_spoof: float) -> dict:
    """Règle ET, volontairement lisible.

    - cosinus < seuil_locuteur            → refusé, mauvais locuteur
    - cosinus ≥ seuil, p_réelle < seuil   → refusé, voix suspecte (clone / synthèse)
    - sinon                               → accepté
    """
    locuteur_ok = cosinus >= seuil_locuteur
    voix_ok = p_reelle >= seuil_spoof
    if not locuteur_ok:
        decision, raison = "refuse_locuteur", "La voix ne correspond pas au locuteur annoncé."
    elif not voix_ok:
        decision, raison = "refuse_suspect", "La voix ressemble au locuteur mais semble synthétique."
    else:
        decision, raison = "accepte", "Locuteur reconnu et voix jugée authentique."
    return {"decision": decision, "raison": raison, "locuteur_ok": locuteur_ok, "voix_ok": voix_ok}
