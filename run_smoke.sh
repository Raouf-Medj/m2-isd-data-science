#!/usr/bin/env bash
# Must finish in < 10 min and rerun a SMALL version of your pipeline end to end. Adapt it at every milestone.
# Run it with the project environment: `uv run bash run_smoke.sh`, or activate .venv first (README.md, Setup).
# Windows: Git Bash (comes with Git for Windows) or WSL, or paste the lines below into PowerShell one by one.
# So that it works everywhere, write plain `python -m ...` lines here: no bash-only syntax (export, $(...), &&-chains).
# Needs `python scripts/fetch_data.py` first (LibriSpeech, the reference transducer). Writes only to results/smoke/.
set -euo pipefail
python -m pytest -q tests/public
# day 3: LocalAgreement-2 and the real-time clock on the mock recogniser (a few seconds, no model download)
python -m speech.streaming_sim --selftest
# day 3: our deployed system (D5), streamed on 2 LibriSpeech utterances, and its front figure
python -m speech.streaming_sim --n 2 --models reference/fastconformer-114M-int8 --out results/smoke/streaming.csv --jsonl results/smoke/results.jsonl
python -m scripts.plot_streaming --results results/smoke/results.jsonl --out results/smoke/streaming_pareto.png --budget 0.2
# final: the limits study (D6) on 2 utterances at one SNR
python -m scripts.limits_noise --n 2 --snrs 10 --systems reference/fastconformer-114M-int8 --jsonl results/smoke/results.jsonl --out results/smoke/limits_noise.png
