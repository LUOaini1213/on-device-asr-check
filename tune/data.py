"""Training batches: speech read from disk piece by piece, with noise mixed in for the noisy run.

Everything random is drawn from the seed, the pass and the batch number. So a run that was interrupted goes on
with the same numbers, and the clean control sees the same sentences in the same order at the same loudness.
"""
import queue
import threading

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft

from asrcheck.mixing import RATE, speech_power
from tune.paths import DATA, read_json
from tune.tokens import encode

SEED = 20270101
BATCH_SECONDS = 80  # of sound with the padding, for one pass over the graphics card
NOISY_SHARE = 0.8
KINDS = {"places": 0.45, "points": 0.25, "wind": 0.30}
RANGES = {"places": (-10.0, 15.0), "points": (-10.0, 15.0), "wind": (-20.0, 5.0)}  # voice over noise, dB
SECOND_NOISE = 0.25
TILT = 3.0  # dB per octave at most
GAIN = (-8.0, 4.0)  # dB


class Speech:
    def __init__(self):
        table = read_json(DATA / "speech" / "train.json")
        for row in table:
            row["tokens"] = encode(row["text"])
        self.table = [row for row in table if row["tokens"]]  # a sentence with a character the model does not know is left out
        self.left_out = len(table) - len(self.table)
        self.samples = np.memmap(DATA / "speech" / "train.pcm", dtype=np.int16, mode="r")

    def read(self, i: int) -> np.ndarray:
        row = self.table[i]
        return self.samples[row["start"]:row["start"] + row["length"]].astype(np.float32) / 32768

    def batches(self, epoch: int) -> list[list[int]]:
        """Sentences of like length together, in an order that changes with every pass."""
        rng = np.random.default_rng([SEED, epoch])
        lengths = np.array([r["length"] for r in self.table]) / RATE
        order = np.argsort(lengths * rng.uniform(0.9, 1.1, len(lengths)))
        out, batch, longest = [], [], 0.0
        for i in order:
            longest_then = max(longest, lengths[i])
            if batch and longest_then * (len(batch) + 1) > BATCH_SECONDS:
                out.append(batch)
                batch, longest_then = [], lengths[i]
            batch.append(int(i))
            longest = longest_then
        out.append(batch)
        return [out[i] for i in rng.permutation(len(out))]


class Noise:
    def __init__(self):
        tables = read_json(DATA / "noise" / "tables.json")
        tables["points"] = read_json(DATA / "slr28" / "points.json")
        self.tables = tables
        paths = {"places": DATA / "noise" / "places.pcm", "wind": DATA / "noise" / "wind.pcm", "points": DATA / "slr28" / "points.pcm"}
        self.samples = {k: np.memmap(p, dtype=np.int16, mode="r") for k, p in paths.items()}

    def piece(self, kind: str, length: int, rng) -> np.ndarray:
        """A stretch of noise. Short recordings are strung together until it is long enough."""
        out = np.zeros(0, dtype=np.float32)
        while len(out) < length:
            _, start, size = self.tables[kind][rng.integers(len(self.tables[kind]))]
            shift = int(rng.integers(max(1, size - (length - len(out)) + 1)))
            part = self.samples[kind][start + shift:start + min(size, shift + length - len(out))].astype(np.float32) / 32768
            level = float(np.sqrt(np.mean(part**2))) if len(part) else 0.0
            if level < 1e-4:  # an empty stretch would be blown up to a hiss
                continue
            if kind == "points":  # single sounds come at very different levels; bring them near each other
                part = part * (0.05 / level * 10 ** (rng.uniform(-6, 6) / 20))
            out = np.concatenate([out, part])
        return out

    def tilt(self, noise: np.ndarray, rng) -> np.ndarray:
        """Make it darker or brighter, turning around 1,000 Hz."""
        size = next_fast_len(len(noise), real=True)
        bend = np.maximum(np.arange(size // 2 + 1) * RATE / size, 50.0) / 1000.0
        return irfft(rfft(noise, size) * bend ** (rng.uniform(-TILT, TILT) / 6.02), size)[:len(noise)].astype(np.float32)

    def add(self, voice: np.ndarray, rng) -> np.ndarray:
        """The voice with one noise, sometimes two, at a strength drawn from the range of the kind."""
        kind = rng.choice(list(KINDS), p=list(KINDS.values()))
        noise = self._one(kind, len(voice), rng)
        if rng.random() < SECOND_NOISE:
            other = rng.choice([k for k in KINDS if k != kind])
            noise = noise + self._one(other, len(voice), rng) * 10 ** (-rng.uniform(0, 10) / 20)
            noise = noise / np.sqrt(np.mean(noise**2))
        strength = rng.uniform(*RANGES[kind])
        return voice + noise * np.sqrt(speech_power(voice) / 10 ** (strength / 10))

    def _one(self, kind: str, length: int, rng) -> np.ndarray:
        noise = self.piece(kind, length, rng)
        if kind != "wind":
            noise = self.tilt(noise, rng)
        return noise / np.sqrt(np.mean(noise**2) + 1e-12)


def make_batch(speech: Speech, noise: Noise | None, rows: list[int], epoch: int, number: int) -> dict:
    """Sound with zeros after each clip's end, its lengths, and the labels."""
    same, extra = np.random.default_rng([SEED, epoch, number, 0]), np.random.default_rng([SEED, epoch, number, 1])
    longest = max(speech.table[i]["length"] for i in rows)
    audio = np.zeros((len(rows), longest), dtype=np.float32)
    for k, i in enumerate(rows):
        voice = speech.read(i) * 10 ** (same.uniform(*GAIN) / 20)
        if noise is not None and extra.random() < NOISY_SHARE:
            voice = noise.add(voice, extra)
        peak = float(np.abs(voice).max())
        audio[k, :len(voice)] = voice * (0.99 / peak) if peak > 0.99 else voice
    return {"audio": audio, "samples": np.array([speech.table[i]["length"] for i in rows]),
            "tokens": [speech.table[i]["tokens"] for i in rows]}


def stream(speech: Speech, noise: Noise | None, epoch: int, first: int, ahead: int = 4):
    """The batches of a pass from number `first` on, made one step ahead in a second thread."""
    waiting: queue.Queue = queue.Queue(maxsize=ahead)
    batches = speech.batches(epoch)

    def work():
        try:
            for number in range(first, len(batches)):
                waiting.put((number, make_batch(speech, noise, batches[number], epoch, number)))
            waiting.put(None)
        except BaseException as error:  # shown where the training can see it
            waiting.put(error)

    threading.Thread(target=work, daemon=True).start()
    while (item := waiting.get()) is not None:
        if isinstance(item, BaseException):
            raise item
        yield item
