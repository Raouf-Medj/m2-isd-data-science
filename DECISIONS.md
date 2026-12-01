# Decision log

One entry per choice we made. Every number comes from a row of `results/results.jsonl` or a figure in
`results/figures/`.

## D1 — Digit models: 5 states × 2 Gaussians   (milestone: d1)
- Question: which size of GMM-HMM should we use to recognise spoken digits?
- Alternatives: 8 sizes: 2, 3, 5 or 8 states × 1 or 2 Gaussians.
- Protocol: FSDD, 300 test recordings, clean and with 4 degradations (white noise, babble, reverberation, telephone), plus one unseen speaker. We measured accuracy, time per digit and number of parameters. One run each.
- Evidence (rows `task=gmm_isolated`; `results/figures/isolated_digits.png`): 5×2 and 8×2 both reach 99.0 % on clean audio. With white noise, 79.0 % vs 77.3 % (about 5 recordings apart, so not a real difference). 8×2 is 1.6× bigger and about 3× slower (40 ms vs 14 ms per digit). 3×2 is the fastest (8 ms) but clearly worse with noise (71.7 %).
- Decision: 5 states × 2 Gaussians: the same accuracy as the biggest model, smaller and faster.
- Would change our mind if: we needed less than 10 ms per digit (then 3 states × 2).

## D2 — Neural model: wav2vec2-base-960h   (milestone: d2)
- Question: which pretrained model should transcribe one sentence at a time on our laptop CPU?
- Alternatives: Whisper-tiny.en (38 M parameters), wav2vec2-base-960h (94 M), Moonshine-tiny (27 M).
- Protocol: the same 200 LibriSpeech test-clean sentences (22.5 min of audio), CPU only, one sentence at a time, one run (`python -m speech.asr_benchmark`). We measured WER, RTF (computing time ÷ audio length) and latency (median and p90).
- Evidence (rows `task=asr, cfg_batch=1`; `results/figures/asr_pareto.png`): wav2vec2 3.32 % WER, RTF 0.062, p90 0.81 s. Moonshine 3.61 %, RTF 0.084, p90 1.14 s. Whisper 4.97 %, RTF 0.173, p90 1.85 s.
- Decision: wav2vec2-base-960h: the fewest errors and the fastest. It is a CTC model, so we can add an n-gram language model to it (D4).
- Would change our mind if: model size mattered most (Moonshine is 3.5× smaller for +0.3 point of WER).

## D3 — One sentence at a time, not 16   (milestone: d2)
- Question: on a CPU, is it faster to process 16 sentences at once?
- Alternatives: batch 1 vs batch 16, same models and data as D2.
- Protocol: as D2.
- Evidence (rows `task=asr`): batch 16 is slower for all three models (wav2vec2: RTF 0.062 → 0.160), and each request waits for the whole batch (p90 23 to 30 s). Padding also broke wav2vec2: 3.32 % → 24.47 % WER. Our guess, not checked: this model is run without an attention mask, so it hears the padding as audio.
- Decision: one sentence at a time.
- Would change our mind if: on a GPU, batching turned out faster.

## D4 — Language model: wav2vec2-960h + 3-gram, α = 0.5, β = 1, 50 candidates   (milestone: d2)
- Question: does an n-gram language model help our CTC model, and with which settings?
- Alternatives: greedy decoding; beam search without a language model; beam search with a pruned 3-gram, α ∈ {0.3, 0.5, 1, 2} × β ∈ {0, 1, 2} × N_beam ∈ {10, 50, 100}. For wav2vec2-base-100h and -960h.
- Protocol: `python -m speech.ctc_lm --arpa data/lm/3-gram.pruned.1e-7.arpa` on the 200 sentences of D2. Settings chosen on the first 100 (dev); the best one tested once on the other 100 (test). We timed the decoding only. Run under WSL on another laptop than D2.
- Evidence (rows `task=ctc_decoding`; `results/figures/ctc_decoding_pareto.png`): beam search alone does not help (dev 3.24 %, same as greedy). With the 3-gram, test WER goes from 3.39 % to 2.85 % for 960h (about 10 fewer errors in 1858 words) and from 5.92 % to 3.93 % for 100h. α is the setting that matters: 0.3 to 1.0 gives 2.34–2.76 % on dev, α = 2 gives 5.10–6.11 %, worse than no language model. Cost: about 5 ms of decoding per sentence.
- Decision: wav2vec2-base-960h + 3-gram, α = 0.5, β = 1, N_beam = 50.
- Would change our mind if: a significance test showed that 10 errors is noise, or users' sentences are very different from LibriSpeech text (a mismatched language model hurts, as on day 1).

## D5 — Deployment: the streaming transducer FastConformer-114M int8   (milestone: d3)
- Question: which system do we put behind the push-to-talk button, on our laptop CPU?
- Alternatives: (a) re-decode an offline model every 0.5, 1 or 2 s and show the words two runs agree on (LocalAgreement-2): Whisper-tiny.en, wav2vec2-base-960h. (b) streaming transducers: FastConformer-114M int8, Zipformer-20M int8, and Zipformer-20M with 1 s of silence first (ours, `my_backends.py`). Our D4 decoder could not run on this laptop: kenlm needs a C++ compiler (see D7).
- Budget: wait after release (`finish_p50`) ≤ 0.2 s, and WER ≤ 5 %.
- Protocol: `python -m speech.streaming_sim`, then `--models` for the zipformers: the same 20 LibriSpeech sentences, a simulated real-time clock with the measured computing time. Demo check: `python -m asr_demo.replay --librispeech data/LibriSpeech --n 8`, which feeds 100 ms chunks like the browser. All on AbdelBaki's laptop (Windows 11, AMD, 8 logical CPUs, CPU only), one run.
- Evidence (rows `task=asr_streaming, cfg_milestone=d3`; `results/figures/streaming_pareto.png`; rows `task=demo_replay, cfg_milestone=d3`):
  - FastConformer: 2.09 % WER, wait 0.18 s, commit lag 0.68 s. The only system within both limits.
  - wav2vec2 + LocalAgreement: 3.39 % WER, wait 1.40 / 1.30 / 0.92 s at step 0.5 / 1 / 2 s. At release it must decode the whole sentence again.
  - Whisper + LocalAgreement: 4.7 to 5.2 % WER, wait 3.8 to 5.0 s.
  - Zipformer-20M: wait 0.03 s but 25.33 % WER (it loses the first words); 10.70 % with 1 s of silence first.
  - Demo replay, 8 recordings: FastConformer shows its first text after 1.0 s and waits 187 ms after release (217 ms at most), as the simulator predicted.
- Decision: deploy FastConformer-114M int8.
- Would change our mind if: memory became the limit (the zipformer is about 5× smaller), a GPU made re-decoding cheap, or very short commands made re-decoding fast enough (D7).

## D6 — Limits: background noise; keep FastConformer, warn below 10 dB   (milestone: final)
- Question: does our choice still hold when the room is noisy?
- Alternatives: FastConformer (D5) vs wav2vec2-base-960h with greedy decoding (D2).
- Protocol: white noise (`speech/degrade.py`) at SNR clean, 20, 10, 5 and 0 dB. Everything else fixed: the same 20 sentences as D5 (383 words), the same noise for both systems (seeded), each recording fed like the demo. One run (`python -m scripts.limits_noise`).
- Evidence (rows `task=limits_noise, cfg_milestone=final`; `results/figures/limits_noise.png`): WER at clean / 20 / 10 / 5 / 0 dB: FastConformer 2.09 / 4.18 / 3.66 / 9.92 / 28.46 %; wav2vec2 3.66 / 5.22 / 19.06 / 59.53 / 89.30 %. Noise does not change the wait (FastConformer 0.17 to 0.19 s). FastConformer at 20 dB vs 10 dB differs by 2 errors: noise in the measurement, not an effect.
- Decision: keep FastConformer. It stays under 5 % down to 10 dB; below that, the app should warn the user that the room is too noisy.
- Would change our mind if: real noise (babble, music, echo) behaves differently from white noise.

## D7 — Our own voices, on a second laptop: keep FastConformer   (milestone: final)
- Question: all our tests used audiobook sentences. Does FastConformer still win with our own voices and short assistant commands? And does our D4 decoder work in the demo on a laptop that has a C++ compiler?
- Alternatives: every system of the demo on the same recordings: FastConformer, Zipformer-20M (with 1 s of silence, and fp32), wav2vec2 + LocalAgreement, our D4 decoder (alone and with LocalAgreement), Whisper-tiny + LocalAgreement.
- Protocol: `python -m asr_demo.server` on Hacene's laptop (Intel i7-11370H, 8 logical CPUs, WSL), where kenlm compiled, so our D4 decoder loads. We read the demo's prompts into the microphone ("set a timer for ten minutes", "how many kilometers are there in a marathon", …), then replayed the same recordings on the other systems with the Replay button. Informal: a few takes, one run, `DSP_MILESTONE` not set.
- Evidence (rows `task=demo` and `task=demo_replay`, `cfg_milestone=untagged`, recordings `20261130-18*`; the sentences read are in `results/demo_recordings/*.txt`):
  - "how many kilometers are there in a marathon" (3.8 s): FastConformer 12.5 % (only "kilometres" spelled the British way), Whisper + LocalAgreement 37.5 %, our D4 decoder 62.5 %, wav2vec2 + LocalAgreement 75 %, zipformer + silence 75 %.
  - "set a timer for ten minutes" (2.2 s): FastConformer 16.7 %, wav2vec2 + LocalAgreement 33 %, Whisper + LocalAgreement 33 %, our D4 decoder 50 %, zipformer 100 %.
  - "the quick brown fox jumps over the lazy dog" (4.0 s): every system 0 % errors.
  - Wait after release: FastConformer 114 to 174 ms on every take after the first one (the first request after starting the server waited 1.9 s: warm-up). Re-decoding grows with the command: wav2vec2 + LocalAgreement 171 to 195 ms on 1.9 to 2.2 s commands, 286 to 303 ms on 3.8 to 4.0 s commands; our D4 decoder 191 to 323 ms on 2.2 to 4.0 s commands, and 1.3 s with LocalAgreement on a 10.8 s recording; Whisper + LocalAgreement 1.1 to 25.7 s.
  - French ("Bonjour, je m'appelle …"): FastConformer writes English-looking words (100 % WER). All our models are English-only.
- Decision: keep FastConformer. With our voices it made the fewest errors on every recording we compared (or tied), and it stayed under 0.2 s after warm-up. Our D4 decoder does run in the demo when kenlm can be compiled, but it waits more than 0.2 s on 4-second commands and made more errors on our voices. Before a live demo, make one warm-up request.
- Would change our mind if: a proper test (more speakers and commands, tagged rows, the demo laptop) showed wav2vec2 + LocalAgreement under 0.2 s with fewer errors on short commands, or users speak another language (we would need a multilingual model).
