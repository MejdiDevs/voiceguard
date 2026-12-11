#!/usr/bin/env bash
# Lance l'API VoiceGuard sur http://localhost:8000
cd "$(dirname "$0")/.." && exec .venv/bin/uvicorn voiceguard.api:app --app-dir backend --port 8000
