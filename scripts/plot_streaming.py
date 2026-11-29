"""Day 3 figure: streaming fronts, from the `asr_streaming` rows of results.jsonl (python -m speech.streaming_sim).

Left: WER of the committed text vs median commit lag (how far behind the speaker the text is while they talk).
Right: WER vs median wait after release (finish_p50, the push-to-talk cost), with the budget of pareto.yaml.
One point per (system, step), labelled with the re-decoding step (LocalAgreement-2); dashed line = the Pareto front (common/pareto.py). Rows written before the
19 Nov simulator (no `cfg_policy` / `finish_p50`) are left out; a configuration measured twice keeps its last run.

    python -m scripts.plot_streaming            # -> results/figures/streaming_pareto.png
"""
from __future__ import annotations

import argparse
from pathlib import Path


def label(r) -> str:
    """Point label: the re-decoding step (the model is in the legend); native streaming models have none."""
    return "" if r.cfg_policy == "native" else f"{r.cfg_step_s:g} s"


def plot(path: Path, out_png: Path, budget_s: float | None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from common.bench import load_records
    from common.pareto import plot_pareto

    df = load_records(path)
    df = df[df.task == "asr_streaming"].copy()
    if "cfg_policy" not in df or "finish_p50" not in df:
        raise SystemExit(f"no current 'asr_streaming' rows in {path}: run `python -m speech.streaming_sim` first")
    df = df.dropna(subset=["cfg_policy", "finish_p50"])
    df = df.drop_duplicates(["model", "cfg_policy", "cfg_step_s"], keep="last").reset_index(drop=True)
    df["wer_pct"] = 100 * df.wer_stream
    df["label"] = [label(r) for r in df.itertuples()]
    n = int(df.cfg_n_utts.max())

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    plot_pareto(df, "lag_p50", "wer_pct", "min", "min", label="label", hue="model", ax=axes[0],
                title=f"WER vs commit lag ({n} LibriSpeech utterances, CPU)")
    axes[0].set(xlabel="median commit lag of correct words (s)", ylabel="WER of the committed text (%)")
    plot_pareto(df, "finish_p50", "wer_pct", "min", "min", label="label", hue="model", ax=axes[1], logx=True,
                budget_x=budget_s, title="WER vs wait after release (push-to-talk)")
    axes[1].set(xlabel="median wait after release, finish_p50 (s, log scale)", ylabel="WER of the committed text (%)")
    for ax in axes:
        ax.legend(fontsize=7)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    print(f"figure: {out_png}")


def main():
    ap = argparse.ArgumentParser(description="Streaming fronts (rows task=asr_streaming).")
    ap.add_argument("--results", type=Path, default=Path("results/results.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("results/figures/streaming_pareto.png"))
    ap.add_argument("--budget", type=float, default=None, help="budget on finish_p50 in seconds (pareto.yaml)")
    args = ap.parse_args()
    plot(args.results, args.out, args.budget)


if __name__ == "__main__":
    main()
