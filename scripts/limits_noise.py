"""Limits study (final): how much does background noise hurt our deployed system, compared with our day-2 model?

One controlled factor: white noise added at a given SNR (speech/degrade.py, the day-1 degradation), everything else
fixed: the same LibriSpeech test-clean utterances as the day-3 streaming run, the same noise samples for every
system (seeded per utterance and SNR), each recording fed like the demo does (100 ms chunks, then release:
asr_demo/metrics.py::run_session_offline), CPU only. One row per (system, SNR) in results.jsonl (task limits_noise):
corpus WER of the final text, median wait after release, RTF.

    python -m scripts.limits_noise                         # 2 systems x 5 conditions x 20 utterances, about 6 min
    python -m scripts.limits_noise --plot                  # figure only, from the rows: results/figures/limits_noise.png
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

SYSTEMS = ["reference/fastconformer-114M-int8", "hf/wav2vec2-base-960h"]   # deployed (D5) and day-2 model (D2)
SNRS = [None, 20, 10, 5, 0]                                                 # None = clean


def run(librispeech: Path, n: int, systems: list[str], snrs: list, jsonl: Path):
    from asr_demo import backends
    from asr_demo.metrics import run_session_offline
    from common.bench import BenchRecord, log_record
    from speech.data import load_librispeech, wer
    from speech.degrade import degrade

    data = load_librispeech(librispeech, n=n)
    print(f"{len(data)} utterances, {sum(len(d['audio']) / d['sr'] for d in data):.0f} s of audio")
    for name in systems:
        backend = backends.get(name)
        for snr in snrs:
            t0 = time.perf_counter()
            refs, hyps, waits, compute, audio_s = [], [], [], 0.0, 0.0
            for k, d in enumerate(data):
                y = np.asarray(d["audio"], np.float32)
                if snr is not None:   # same noise for every system: seed = (utterance, SNR)
                    y = degrade(y, d["sr"], "noise", rng=np.random.default_rng([k, snr]), snr_db=snr).astype(np.float32)
                m = run_session_offline(backend, y, d["sr"], d["text"])
                refs.append(d["text"])
                hyps.append(m["text"])
                waits.append(m["final_latency_ms"] / 1000)
                compute += m["rtf"] * m["audio_s"]
                audio_s += m["audio_s"]
            row = dict(wer=wer(refs, hyps), wait_p50_s=float(np.median(waits)), wait_p90_s=float(np.percentile(waits, 90)),
                       rtf=compute / audio_s)
            cond = "clean" if snr is None else f"white {snr} dB"
            print(f"  {name:40s} {cond:14s} WER {100 * row['wer']:6.2f} %  wait p50 {row['wait_p50_s']:.3f} s  "
                  f"RTF {row['rtf']:.3f}  ({time.perf_counter() - t0:.0f} s)")
            log_record(BenchRecord("limits_noise", name, dict(noise="white" if snr is not None else "none",
                                                              snr_db=snr, condition=cond, n_utts=len(data),
                                                              device="cpu"), row), jsonl)


def plot(jsonl: Path, out_png: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from common.bench import load_records

    df = load_records(jsonl)
    df = df[df.task == "limits_noise"].drop_duplicates(["model", "cfg_condition"], keep="last")
    if df.empty:
        raise SystemExit(f"no 'limits_noise' rows in {jsonl}: run `python -m scripts.limits_noise` first")
    order = ["clean"] + [f"white {s} dB" for s in SNRS if s is not None]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, g in df.groupby("model", sort=False):
        g = g.set_index("cfg_condition").reindex(order)
        ax.plot(range(len(order)), 100 * g.wer, "o-", label=name)
        for i, w in enumerate(100 * g.wer):
            if np.isfinite(w):
                ax.annotate(f"{w:.1f}", (i, w), fontsize=7, xytext=(3, 4), textcoords="offset points")
    ax.set_xticks(range(len(order)), ["clean", "20 dB", "10 dB", "5 dB", "0 dB"])
    ax.set(xlabel="white noise, signal-to-noise ratio (lower = noisier)", ylabel="WER (%)",
           title=f"Limits: WER under white noise ({int(df.cfg_n_utts.max())} LibriSpeech utterances, CPU)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    print(f"figure: {out_png}")


def main():
    ap = argparse.ArgumentParser(description="Limits study: WER under white noise (rows task=limits_noise).")
    ap.add_argument("--librispeech", type=Path, default=Path("data/LibriSpeech"))
    ap.add_argument("--n", type=int, default=20, help="LibriSpeech test-clean utterances (the day-3 ones)")
    ap.add_argument("--systems", nargs="+", default=SYSTEMS)
    ap.add_argument("--snrs", type=float, nargs="+", default=None, help="SNRs in dB (default: clean, 20, 10, 5, 0)")
    ap.add_argument("--jsonl", type=Path, default=Path("results/results.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("results/figures/limits_noise.png"))
    ap.add_argument("--plot", action="store_true", help="only draw the figure from the existing rows")
    args = ap.parse_args()
    if not args.plot:
        snrs = SNRS if args.snrs is None else [int(s) if float(s).is_integer() else s for s in args.snrs]
        run(args.librispeech, args.n, args.systems, snrs, args.jsonl)
    plot(args.jsonl, args.out)


if __name__ == "__main__":
    main()
