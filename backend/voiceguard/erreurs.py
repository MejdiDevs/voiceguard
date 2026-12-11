"""Erreurs métier, avec des messages directement affichables à l'utilisateur."""


class ErreurVoiceGuard(Exception):
    """Erreur attendue : le message est destiné à l'utilisateur final."""

    def __init__(self, message: str, code: str = "erreur", statut: int = 400):
        super().__init__(message)
        self.message, self.code, self.statut = message, code, statut
