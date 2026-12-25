"""The five models behind one interface. All run on the processor with two threads.

Zipformer and Conformer take the single best next token (greedy search). Whisper runs with the settings
its library uses by default, and once more the way it was first planned (docs/design.md, section 10).
Every engine returns the text and how probable the model found the tokens it wrote.
"""
import os
import time

import numpy as np

from asrcheck.sampling import ROOT

THREADS = 2
RATE = 16000
PACKET = 320  # samples handed to the streaming model at a time: 20 ms
TAIL = 10560  # 0.66 s of silence after the end, so the streaming model can finish its last chunk

FILES = {"fp32": ("encoder-epoch-99-avg-1.onnx", "decoder-epoch-99-avg-1.onnx", "joiner-epoch-99-avg-1.onnx"),
         # The published 8-bit set keeps the small decoder in full precision.
         "int8": ("encoder-epoch-99-avg-1.int8.onnx", "decoder-epoch-99-avg-1.onnx", "joiner-epoch-99-avg-1.int8.onnx")}
MODELS = {"zipformer-fp32": ("zipformer", "fp32"), "zipformer-int8": ("zipformer", "int8"),
          "conformer-fp32": ("conformer", "fp32"), "conformer-int8": ("conformer", "int8"),
          "whisper-small-int8": ("whisper", "int8")}
PLANNED_WHISPER = "whisper-small-int8-greedy"
ALL = {**MODELS, PLANNED_WHISPER: ("whisper-greedy", "int8")}
WHISPER_FILE = "model.bin"
WHISPER_REVISION = "536b0662742c02347bc0e980a01041f333bce120"


def whisper_folder():
    """The model is read from the local cache and never fetched while scoring."""
    from huggingface_hub import snapshot_download

    return snapshot_download("Systran/faster-whisper-small", revision=WHISPER_REVISION,
                             allow_patterns=["config.json", "model.bin", "tokenizer.json", "vocabulary.txt"],
                             local_files_only="ASR_FETCH_WHISPER" not in os.environ)


def file_sizes(name: str) -> dict[str, int]:
    family, precision = ALL[name]
    if family.startswith("whisper"):
        return {WHISPER_FILE: os.path.getsize(os.path.join(whisper_folder(), WHISPER_FILE))}
    return {f: os.path.getsize(ROOT / "models" / family / f) for f in FILES[precision]}


def _paths(family: str, precision: str) -> dict:
    encoder, decoder, joiner = (str(ROOT / "models" / family / f) for f in FILES[precision])
    return dict(encoder=encoder, decoder=decoder, joiner=joiner, num_threads=THREADS,
                tokens=str(ROOT / "models" / family / "tokens.txt"), decoding_method="greedy_search")


class Zipformer:
    """Listens in chunks and writes while the person is still talking."""

    streaming = True

    def __init__(self, precision: str):
        import sherpa_onnx

        self.recogniser = sherpa_onnx.OnlineRecognizer.from_transducer(**_paths("zipformer", precision))

    def transcribe(self, audio: np.ndarray) -> dict:
        """Feed the sound packet by packet. steps holds (audio heard, compute time, characters so far)."""
        recogniser, stream = self.recogniser, self.recogniser.create_stream()
        audio = np.concatenate([audio, np.zeros(TAIL, np.float32)]).astype(np.float32)
        steps, spent = [], 0.0
        for start in range(0, len(audio), PACKET):
            packet = audio[start:start + PACKET]
            began = time.perf_counter()
            stream.accept_waveform(RATE, packet)
            decoded = False
            while recogniser.is_ready(stream):
                recogniser.decode_stream(stream)
                decoded = True
            took = time.perf_counter() - began
            spent += took
            if decoded:
                steps.append([round((start + len(packet)) / RATE, 3), round(took, 4),
                              len(recogniser.get_result(stream))])
        result = recogniser.get_result_all(stream)
        return dict(text=result.text, logprobs=list(result.ys_probs), compute_s=spent, steps=steps)


class Conformer:
    """Waits for the whole sentence, then writes it."""

    streaming = False

    def __init__(self, precision: str):
        import sherpa_onnx

        self.recogniser = sherpa_onnx.OfflineRecognizer.from_transducer(**_paths("conformer", precision))

    def transcribe(self, audio: np.ndarray) -> dict:
        began = time.perf_counter()
        stream = self.recogniser.create_stream()
        stream.accept_waveform(RATE, audio.astype(np.float32))
        self.recogniser.decode_stream(stream)
        return dict(text=stream.result.text, logprobs=list(stream.result.ys_log_probs),
                    compute_s=time.perf_counter() - began)


class Whisper:
    """Waits for the whole sentence. Told that the language is Chinese; no prompt.

    By default the library keeps the five best texts while writing, and tries again with some chance
    when the result repeats itself or looks improbable. The planned run switched both off.
    """

    streaming = False
    options: dict = {}

    def __init__(self, precision: str):
        import ctranslate2
        from faster_whisper import WhisperModel

        ctranslate2.set_random_seed(20261225)  # only the second tries use chance
        self.model = WhisperModel(whisper_folder(), device="cpu", compute_type=precision, cpu_threads=THREADS)

    def transcribe(self, audio: np.ndarray) -> dict:
        began = time.perf_counter()
        segments, _ = self.model.transcribe(audio.astype(np.float32), language="zh", **self.options)
        segments = list(segments)
        spent = time.perf_counter() - began
        tokens = sum(len(s.tokens) for s in segments)
        mean = sum(s.avg_logprob * len(s.tokens) for s in segments) / tokens if tokens else None
        return dict(text="".join(s.text for s in segments), mean_logprob=mean, tokens=tokens, compute_s=spent)


class GreedyWhisper(Whisper):
    """The planned run: one best token at a time, no second try."""

    options = dict(beam_size=1, temperature=0.0, condition_on_previous_text=False)


def load(name: str):
    family, precision = ALL[name]
    return {"zipformer": Zipformer, "conformer": Conformer, "whisper": Whisper,
            "whisper-greedy": GreedyWhisper}[family](precision)


def confidence(output: dict) -> float:
    """Geometric mean of the probabilities of the tokens written; 0 when nothing was written."""
    mean = output["mean_logprob"] if "mean_logprob" in output else (
        float(np.mean(output["logprobs"])) if output["logprobs"] else None)
    return 0.0 if mean is None or not output["text"].strip() else float(np.exp(mean))
