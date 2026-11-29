"""Register YOUR systems here: they appear in the demo's backend list (python -m asr_demo.server), in
`python -m asr_demo.replay --backends ...` and in `python -m speech.streaming_sim --models ...`.
Same contract as the provided ones (asr_demo/contract.py). Uncomment and adapt (lecture L6, "Hijack the demo")."""
from asr_demo.backends import CTCWithLM, SherpaTransducer, ZIPFORMER_20M, get, register
from speech.streaming_live import LocalAgreementBackend

# Our d2 choice (DECISIONS.md D4): wav2vec2-base-960h + pruned 3-gram, alpha=0.5, beta=1.0, N_beam=50.
# Needs kenlm (compiled: a C++ compiler or WSL2, README.md); without it the demo lists it as unavailable.
register("student/ctc960h+3gram", "wav2vec2-base-960h + 3-gram, our d2 choice (alpha=0.5, beta=1, N_beam=50)")(
    lambda: CTCWithLM("facebook/wav2vec2-base-960h", "lm/3-gram.pruned.1e-7.arpa", alpha=0.5, beta=1.0, beam=50))

# Our LocalAgreement-2 around it, 2 s step (the step where wav2vec2 never falls behind on our laptop, D5).
register("student/local-agreement(ctc960h+3gram)", "our LocalAgreement-2 around our d2 decoder, 2 s step")(
    lambda: LocalAgreementBackend(get("student/ctc960h+3gram"), step_s=2.0))

# The small streaming transducer with 1 s of silence first (it loses the first words without it, lecture L6).
register("student/zipformer-20M+lead1s", "20M zipformer int8, 1 s of silence first")(
    lambda: SherpaTransducer(ZIPFORMER_20M, int8=True, lead_s=1.0))

# The examples provided with the course:
# from asr_demo.backends import CTCWithLM, SherpaTransducer, ZIPFORMER_20M, get, register
# from speech.streaming_live import LocalAgreementBackend
#
# 1. Your day-2 decoder, with the values your sweep chose on dev (DECISIONS.md, d2):
# register("student/ctc+3gram", "wav2vec2-base-100h + 3-gram, our d2 choice (alpha=0.5, beta=1, N_beam=10)")(
#     lambda: CTCWithLM("facebook/wav2vec2-base-100h", "lm/3-gram.pruned.1e-7.arpa", alpha=0.5, beta=1.0, beam=10))
#
# 2. Your day-3 streaming policy around it (stretch: speech/streaming_live.py):
# register("student/local-agreement(ctc+3gram)", "our LocalAgreement-2, 0.5 s step")(
#     lambda: LocalAgreementBackend(get("student/ctc+3gram"), step_s=0.5))
#
# 3. A streaming transducer with silence before the speech (the 20M zipformer loses first words without it):
# register("student/zipformer-20M+lead1s", "20M zipformer, 1 s of silence first")(
#     lambda: SherpaTransducer(ZIPFORMER_20M, int8=True, lead_s=1.0))
#
# 4. Anything else: a class with transcribe(audio) -> lower-case words (16 kHz float32 in).
# import numpy as np
# from asr_demo.contract import OfflineBackend
#
# @register("student/my-model", "what it is, in one line")
# class Mine(OfflineBackend):
#     def __init__(self):
#         ...                                   # load the model ONCE
#     def transcribe(self, audio: np.ndarray) -> str:
#         ...
