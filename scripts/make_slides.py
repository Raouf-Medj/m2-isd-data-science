"""Defence slides (15 min) -> slides.pdf, built with matplotlib from our figures; the numbers are those of
DECISIONS.md (D1-D6) and REPORT.md, which cite the rows of results/results.jsonl.

    python -m scripts.make_slides            # -> slides.pdf
"""
from __future__ import annotations

import argparse
from pathlib import Path

FIG = Path("results/figures")

# (title, bullets, figure or None)
SLIDES = [
    ("Project S: a push-to-talk speech recogniser on a laptop CPU",
     ["M2 ISD, Data science. Group: AbdelBakiY, haceneourlis, Raouf-Medj, mohand",
      "",
      "Question: which recogniser do we put behind a push-to-talk button, on our laptop CPU, and how fast and accurate is it?",
      "",
      "Answer: the streaming transducer FastConformer-114M int8: 2.1 % WER, 0.18 s wait after release."], None),
    ("Task and budget",
     ["Use case: hold the button, speak one sentence, release, read the text",
      "Machine: our laptop CPU (Windows 11, 8 logical CPUs, no GPU) = the demo machine",
      "No training: we choose and configure pretrained components",
      "",
      "Budget: wait after release (median) <= 0.2 s (feels immediate), and WER <= 5 % on read English (LibriSpeech test-clean)",
      "",
      "Method: change one knob at a time, measure, keep the Pareto front"], None),
    ("Day 1: classical GMM-HMM on spoken digits (D1)",
     ["8 configurations: 2-8 states x 1-2 Gaussians",
      "Kept 5 states x 2 Gaussians: 99.0 % clean, same as 8 states, but smaller and faster",
      "Better on white noise (79.0 vs 77.3 %)",
      "Digit strings: word loop + Viterbi, then a bigram LM: the LM helps more when the audio is noisy"], FIG / "isolated_digits.png"),
    ("Day 2: which neural model? (D2, D3)",
     ["3 small pretrained models, 200 LibriSpeech utterances, CPU",
      "wav2vec2-base-960h: lowest WER (3.32 %) and fastest (p90 814 ms)",
      "Whisper-tiny.en 4.97 %, Moonshine-tiny 3.61 %",
      "Batch 16 is slower on a CPU: batch 1 (D3)"], FIG / "asr_pareto.png"),
    ("Day 2: does a language model help? (D4)",
     ["CTC beam search + 3-gram LM, tuned on dev, reported on test",
      "Test WER 3.39 % (greedy) -> 2.85 % (3-gram)",
      "Cost: about 5 ms of decoding per utterance",
      "alpha (LM weight) is the knob that matters: too large (2.0) makes it worse than no LM",
      "Kept alpha = 0.5, beta = 1.0, N_beam = 50"], FIG / "ctc_decoding_pareto.png"),
    ("Day 3: two ways to stream",
     ["1. Re-decode an offline model every step (0.5 / 1 / 2 s)",
      "   and commit the words the last 2 hypotheses agree on (LocalAgreement-2)",
      "   -> at release it must decode the whole sentence again: the wait grows with the sentence",
      "",
      "2. A native streaming transducer: extends its text every 100 ms chunk; a word is final when the next one starts",
      "   -> at release only the last chunk is left: short, constant wait",
      "",
      "Same 20 utterances, simulated real-time clock with measured compute, our laptop"], None),
    ("Day 3: the streaming front (D5)",
     ["FastConformer: 2.09 % WER, 0.18 s wait, 0.68 s lag: the only system in both budgets",
      "wav2vec2 + LocalAgreement: 3.39 %, wait 0.9-1.4 s;  Whisper-tiny: 4.7-5.2 %, wait 3.8-5.0 s",
      "Zipformer-20M: 0.03 s wait but 25.3 % WER (loses first words); 10.7 % with 1 s of silence first"],
     FIG / "streaming_pareto.png"),
    ("Decision and demo check (D5)",
     ["Deploy: reference/fastconformer-114M-int8 (int8, ONNX, CPU, 100 ms chunks)",
      "",
      "Predicted from the simulator: first text after ~1 s, wait ~0.18 s, WER ~2 %",
      "Demo replay (8 recordings, browser pipeline): first text after 1.0 s, wait 187 ms median, 217 ms max -> prediction confirmed",
      "",
      "Why not our day-2 system? Re-decoding waits about 1 s at release, and its LM library (kenlm) cannot be compiled on the demo laptop"], None),
    ("Limits: background noise (D6)",
     ["White noise at decreasing SNR, same 20 utterances, same noise for both",
      "FastConformer stays <= 5 % down to 10 dB; 9.9 % at 5 dB; 28.5 % at 0 dB",
      "wav2vec2: 19.1 % at 10 dB (5x more errors), 89.3 % at 0 dB",
      "Noise does not change the wait"], FIG / "limits_noise.png"),
    ("What we would say with caution",
     ["20 utterances = 383 words: 1 error = 0.26 point of WER; a few errors apart is noise",
      "Read audiobook speech only: our own voices, accents, spontaneous speech not measured",
      "Only white noise tested: babble, music, reverberation may differ",
      "Day-2 LM measured on another machine (no compiler for kenlm on the demo laptop)",
      "Whisper's streaming timing is irregular (suspected repeated-token loops, not checked)",
      "",
      "Would change our decision: a live test far above 0.2 s or 5 %, a memory limit (then the small zipformer), or a GPU (then re-decoding becomes cheap)"], None),
    ("Summary",
     ["Day 1: GMM-HMM 5 states x 2 Gaussians, 99 % on clean digits",
      "Day 2: wav2vec2-base-960h, + 3-gram LM: 2.85 % WER",
      "Day 3: streaming transducer FastConformer: 2.09 % WER, 0.18 s wait after release",
      "Limits: robust down to 10 dB SNR",
      "",
      "Everything is reproducible: README.md lists the commands, results.jsonl holds every row, run_smoke.sh reruns a small version in under 2 minutes",
      "",
      "Thank you. Questions?"], None),
]


def _lines(bullets: list[str], width: int) -> list[tuple[str, bool]]:
    """(text, is_new_bullet) lines: each bullet wrapped at `width` characters; a bullet starting with spaces or
    with "1." / "2." is shown without a bullet sign, and an empty string is a blank line."""
    import textwrap
    out = []
    for b in bullets:
        if not b:
            out.append(("", False))
            continue
        plain = b.startswith(" ") or b[:2] in ("1.", "2.")
        for k, piece in enumerate(textwrap.wrap(b.strip(), width)):
            indent = "     " if (plain and b.startswith(" ")) or k else ""
            out.append(((indent + piece) if plain or k else "• " + piece, False))
    return out


def render(out: Path, png_dir: Path | None = None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(out) as pdf:
        for i, (title, bullets, fig_path) in enumerate(SLIDES, 1):
            fig = plt.figure(figsize=(13.33, 7.5))
            fig.patch.set_facecolor("white")
            fig.text(0.04, 0.92, title, fontsize=24, weight="bold", color="#1f3b63", va="top")
            fig.add_artist(plt.Line2D([0.04, 0.96], [0.84, 0.84], color="#1f3b63", lw=2))
            img = mpimg.imread(fig_path) if fig_path is not None and Path(fig_path).exists() else None
            wide = img is not None and img.shape[1] / img.shape[0] > 1.8   # two-panel figure: under the text
            if img is None:
                lines, size, step, y = _lines(bullets, 80), 17, 0.065, 0.78
            elif wide:
                lines, size, step, y = _lines(bullets, 110), 13, 0.045, 0.80
            else:
                lines, size, step, y = _lines(bullets, 38), 14, 0.055, 0.78
            for text, _ in lines:
                fig.text(0.05, y, text, fontsize=size, va="top")
                y -= step
            if img is not None:
                ax = fig.add_axes([0.04, 0.04, 0.92, y - 0.06] if wide else [0.44, 0.05, 0.54, 0.76])
                ax.imshow(img)
                ax.axis("off")
                fig.text(0.96, 0.015, str(fig_path).replace("\\", "/"), fontsize=8, color="gray", ha="right")
            fig.text(0.04, 0.015, f"{i} / {len(SLIDES)}", fontsize=9, color="gray")
            pdf.savefig(fig)
            if png_dir:   # page previews, to check the layout
                png_dir.mkdir(parents=True, exist_ok=True)
                fig.savefig(png_dir / f"slide_{i:02d}.png", dpi=60)
            plt.close(fig)
    print(f"slides: {out} ({len(SLIDES)} pages)")


def main():
    ap = argparse.ArgumentParser(description="Defence slides -> slides.pdf")
    ap.add_argument("--out", type=Path, default=Path("slides.pdf"))
    ap.add_argument("--png-dir", type=Path, default=None, help="also write one PNG per slide (layout check)")
    args = ap.parse_args()
    render(args.out, args.png_dir)


if __name__ == "__main__":
    main()
