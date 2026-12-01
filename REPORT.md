# Project S — Report: a push-to-talk speech recogniser on a laptop CPU

Every number below comes from a row of `results/results.jsonl` or a figure of `results/figures/`; the decision
entries D1–D7 of `DECISIONS.md` give the full evidence and the alternatives we rejected.

## Task and constraints
We build the recogniser behind a **push-to-talk button**: the user holds the button, speaks one sentence, releases
it, and reads the text. It runs on **our laptop CPU** (Windows 11, 8 logical CPUs, no GPU), which is also the demo
machine. We did not train neural models: we chose and configured pretrained components.

Two numbers describe a request for this use case, and they define our budget:
- **wait after release** (`finish_p50`, median, seconds): the answer should follow the release within **0.2 s**;
- **WER** of the final text: at most **5 %** on read English speech (LibriSpeech test-clean).

The time the partial text lags behind the speaker while they talk (commit lag, `lag_p50`) is a secondary axis.

## Method
We went from a classical recogniser to a streaming neural one, one decision at a time:
1. **Day 1, classical (digits).** A GMM-HMM per digit (FSDD). We compared 8 configurations (2–8 states × 1–2
   mixtures) and kept **5 states × 2 mixtures** (D1): 99.0 % clean accuracy like the 8-state model, but smaller
   and faster, and better on white noise (79.0 vs 77.3 %). For digit strings we added a word loop with Viterbi
   decoding, then a bigram LM; the LM helps more as the noise grows (`results/figures/connected_digits_lm.png`).
2. **Day 2, neural (LibriSpeech).** We benchmarked three small pretrained models and kept **wav2vec2-base-960h
   at batch 1** (D2): lowest WER (3.32 %) and fastest (p90 814 ms) of Whisper-tiny.en, Moonshine-tiny and
   wav2vec2. Batching 16 utterances is slower on a CPU (D3). An external **3-gram LM** with beam search lowers
   the test WER from 3.39 % to 2.85 % for a few milliseconds of decoding (D4: α = 0.5, β = 1.0, N_beam = 50).
3. **Day 3, deployment (streaming).** An offline model only gives text after the release, and the wait grows with
   the sentence. We compared two ways to show text while the user speaks: re-decoding an offline model with
   **LocalAgreement-2**, or a **native streaming transducer**. We chose the transducer **FastConformer-114M int8**
   (D5).
4. **Final, limits.** We tested how the deployed system degrades with background noise (D6), and checked it
   informally with our own voices (D7).

## Benchmark protocol
- **Same data for every system**: 200 LibriSpeech test-clean utterances on day 2 (dev = first 100 for tuning the
  LM, test = other 100 for reporting); the same 20 utterances for every streaming system and for the limits study.
- **Same machine** for all day-3 and final rows (the demo laptop), CPU only, one run per configuration.
- **Streaming metrics** (`speech/streaming_sim.py`): audio arrives in real time, the model is busy for the
  measured compute of each call. Commit lag = time a word is committed − time it ends in the audio (from a CTC
  forced alignment of the reference, the same for every model). Wait after release = end of the last call − end
  of the audio.
- **Demo check** (`python -m asr_demo.replay`): 8 recordings fed exactly as the browser does (100 ms chunks, then
  release).
- **One knob at a time**: step ∈ {0.5, 1, 2} s for re-decoding; SNR ∈ {clean, 20, 10, 5, 0} dB for the limits study.
- Latency is reported with medians and a tail percentile (`lag_p90`, `lat_p90_ms`).

## Pareto analysis
Main front (`results/pareto.yaml`, figure `results/figures/streaming_pareto.png`): WER of the streamed text against
the wait after release, on the 20 utterances.

| System (rows `task=asr_streaming`) | WER | wait after release (p50) | commit lag (p50) | on the front |
|---|---|---|---|---|
| FastConformer-114M int8, native | **2.09 %** | **0.180 s** | 0.68 s | yes (chosen) |
| Zipformer-20M int8 + 1 s silence first, native | 10.70 % | 0.027 s | 0.72 s | yes |
| Zipformer-20M int8, native | 25.33 % | 0.028 s | 0.72 s | no |
| wav2vec2-960h + LocalAgreement-2, step 2 s | 3.39 % | 0.92 s | 3.75 s | no |
| wav2vec2-960h + LocalAgreement-2, step 0.5 s | 3.39 % | 1.40 s | 1.57 s | no |
| Whisper-tiny.en + LocalAgreement-2, step 2 s | 4.70 % | 3.83 s | 6.50 s | no |

- Only two systems are on the front. FastConformer is the only one that meets **both** budgets (0.2 s, 5 %).
- Re-decoding cannot meet the wait budget: at release it must decode the whole buffer once more, so the wait is
  about one full decoding (0.9–1.4 s for wav2vec2, about 4 s for Whisper). A larger step lowers the wait but raises
  the commit lag: the step trades one latency for the other.
- The small zipformer is 6× cheaper in compute (RTF 0.05 vs 0.32) but loses the first words; feeding 1 s of
  silence first more than halves its WER (25.3 → 10.7 %), still over budget.
- The demo replay confirmed the prediction for FastConformer: first partial after 1.0 s of audio, wait after
  release 187 ms (p50), at most 217 ms on 8 recordings.

## Pipeline
What we deploy (`reference/fastconformer-114M-int8`, registered in the demo, `asr_demo/backends.py`):
1. The browser sends 100 ms audio chunks (16 kHz) while the button is held.
2. The streaming transducer (FastConformer encoder with 80 ms look-ahead, int8, ONNX runtime via sherpa-onnx, CPU)
   extends its hypothesis at every chunk, with greedy search.
3. A word is shown as final once the model has started the next word (`stream_native`); the last word may still
   grow.
4. At release, `finish()` flushes the last chunk and returns the final text, about 0.18 s later.

Our own systems are in `my_backends.py`: our day-2 decoder (wav2vec2-960h + 3-gram), LocalAgreement-2 around it,
and the 20M zipformer with 1 s of leading silence.

## Limits
- **Noise (our controlled study, D6, `results/figures/limits_noise.png`).** White noise at decreasing SNR, same
  20 utterances, same noise for both systems:

  | SNR | clean | 20 dB | 10 dB | 5 dB | 0 dB |
  |---|---|---|---|---|---|
  | FastConformer (deployed) | 2.09 % | 4.18 % | 3.66 % | 9.92 % | 28.46 % |
  | wav2vec2-960h (day 2) | 3.66 % | 5.22 % | 19.06 % | 59.53 % | 89.30 % |

  The deployed system stays within the 5 % budget down to 10 dB SNR. At 5 dB it reaches about 10 %, and at 0 dB it
  is unusable. wav2vec2 degrades much faster (5× more errors at 10 dB). Noise does not change the wait after
  release. Only white noise was tested; babble, music or reverberation may behave differently.
- **Small samples.** 20 utterances (383 words) for streaming: one error is 0.26 point of WER. Differences of a few
  errors (FastConformer at 20 vs 10 dB: 16 vs 14 errors) are noise, not effects.
- **Read speech, and only an informal check with our own voices.** LibriSpeech is read audiobook speech. With our
  own accented voices we only made a few informal takes in the live demo (D7, rows `task=demo` and
  `task=demo_replay`, `cfg_milestone=untagged`): FastConformer still made the fewest errors (12.5 % against 62.5 to
  75 % for the wav2vec2 systems on one command) and stayed under 0.2 s after a warm-up request, but this is not a
  full test. Spontaneous speech and other languages were not measured: all our models are English-only.
- **Our day-2 LM needs a C++ compiler.** `kenlm` could not be built on the laptop used for the day-3 rows, so the
  D4 decoder was benchmarked on another machine. On a laptop with a compiler it runs in the demo (D7), but after a
  4-second command it waits about 0.3 s, over our 0.2 s budget.
- **Whisper timing.** Whisper-tiny's RTF in the streaming run is not monotonic in the step (2.99 / 18.69 / 1.31);
  we suspect repeated-token loops on cut buffers but did not check. It does not change the decision: Whisper is far
  from the front in any case.
- **Simulator flush.** `simulate_streaming` restarts its buffer after 15 s, so a word cut at the boundary may be
  lost on long audio.

## Reproducibility
- Environment: `pyproject.toml` + `uv.lock` (`uv sync`), or `requirements.txt`; data and models with
  `python scripts/fetch_data.py`. Day-2 LM decoding also needs `kenlm` (README, "Setup").
- Every command that produced our rows and figures is listed in `README.md` ("Our group"). Rows carry the hardware
  (`hw_*`) and the milestone (`cfg_milestone`) they were produced for.
- `bash run_smoke.sh` (under 2 minutes on our laptop) runs the public tests, the streaming simulator, our deployed
  system on 2 utterances, and the limits study on 2 utterances.
- Public tests: `pytest -m "d1 or d2 or d3 or stretch"` passes (35 tests).

## Contributions
From the git history (details in `README.md`):
- **AbdelBakiY**: day-1 connected digits; day-2 CTC decoding functions, D2–D3; day-3 streaming, benchmarks, D5;
  limits study D6, report, slides.
- **haceneourlis**: day-1 isolated digits and word loop, D1; day-2 CTC + LM sweep, D4; first day-3 simulator.
- **Raouf-Medj**: day-1 Pareto mask and bigram training; day-2 CTC + LM.
- **mohand**: day-1 n-gram LM and Viterbi decoding; day-2 first benchmark function.
