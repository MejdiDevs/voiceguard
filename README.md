# VoiceGuard

A voice authentication prototype that answers two questions at once: **is this the right person, and is it a real human voice?** It catches the case where someone plays a cloned (AI-generated) voice of the target.

## How it works
1. **Speaker check**: a pretrained ECAPA-TDNN (SpeechBrain) turns the voice into a 192-number fingerprint. Only fingerprints are stored, never the audio. The score is the cosine similarity to the enrolled fingerprint.
2. **Fake-voice check**: LFCC features go into an LCNN (Max-Feature-Map activation) that outputs the probability the voice is real. A GMM baseline is included for comparison.
3. **Decision**: accepted only if both checks pass. Otherwise it says *wrong speaker* or *suspicious voice*. There is also 1-to-N identification.

Everything runs locally on CPU in under 0.4 s for 5 s of audio.

## Stack
Python 3.11, PyTorch, SpeechBrain, FastAPI, React + Vite. The UI is in French.

## Results (honest version)
| Module | Result | Goal |
|---|---|---|
| Speaker verification (LibriSpeech test-clean) | EER 1.11 % | < 3 % met |
| Fake-voice detector (ASVspoof 2019 LA eval, unseen attacks) | GMM 13.9 %, LCNN 22.3 % | < 10 % **not met** |
| Full system, fraction of attacks accepted | 74 % without detector, 32 % with | |

- A speaker model alone accepts every XTTS clone in the demo set, which is why the detector exists.
- The detector was fine-tuned on real voices and XTTS clones to fix the domain gap. Test and training use the same generator, so that gain is optimistic.
- 5 of 12 demo clones still get accepted, and physical replay attacks are not covered by the training data.

## Quick start
```bash
make installer     # Python environment
make donnees       # download LibriSpeech + ASVspoof 2019 LA (about 8 GB)
make api           # backend on :8000
make interface     # frontend on :5173
make test-demo     # run the 33 demo cases
```
See the `Makefile` for training and evaluation targets (`entrainer`, `antispoof`, `systeme`, `adaptation`, `clonage`).

## Layout
- `backend/voiceguard/`: API and models
- `frontend/`: React interface
- `scripts/`: data prep, training, evaluation, figures
- `demo/`: sample voices, XTTS clones, degraded files, `cas_de_test.csv`
- `docs/PLAN.md`: full technical plan and measured results (French)
- `resultats/`: metrics and figures

## Licenses
ECAPA weights: Apache-2.0. ASVspoof 2019 LA: ODC-By. LibriSpeech: CC BY 4.0. XTTS-v2 clones: Coqui CPML, non-commercial use only.
