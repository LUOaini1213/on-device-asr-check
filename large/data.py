"""Training batches of the third version: every sentence once, with more varied noise than in the second version.

As before, everything random is drawn from the seed and the number of the batch, so an interrupted run goes on with the same numbers.
"""
import io
import queue
import threading

import numpy as np

from asrcheck.mixing import RATE, speech_power
from tune import data as second
from tune.paths import DATA, read_json

SEED = 20270601
NOISY_SHARE = 0.7
KINDS = {"places": 0.45, "wind": 0.25, "points": 0.15, "voices": 0.15}
RANGES = {"places": (-10.0, 15.0), "points": (-10.0, 15.0), "wind": (-20.0, 5.0), "voices": (0.0, 20.0)}  # voice over noise, dB
SECOND_NOISE = 0.25
SPEED = (0.75, 1.33)
GUST = 12.0  # dB between the loudest and the quietest moment at most
MADE_WIND = 0.4  # share of the generated wind among all wind
CROWD = (3, 7)
# Two mixtures of noise. "first" is the one of the first session. "hard" adds street traffic as a kind of its own, and draws six in ten of the noisy
# sentences from the strengths where most errors are made (design, section 36).
RECIPES = {
    "first": {"kinds": KINDS, "hard": 0.0},
    "hard": {"kinds": {"places": 0.35, "traffic": 0.15, "wind": 0.25, "points": 0.10, "voices": 0.15}, "hard": 0.6},
}
HARD_RANGES = {"places": (-10.0, 0.0), "traffic": (-10.0, 0.0), "points": (-10.0, 0.0), "wind": (-20.0, -10.0), "voices": (0.0, 8.0)}
RANGES = {**RANGES, "traffic": RANGES["places"]}
GAIN = second.GAIN
ENGLISH_EVERY = 40  # every 40th batch holds sentences with English words


def unpack(flac: np.ndarray, row: dict) -> np.ndarray:
    import soundfile

    sound = soundfile.read(io.BytesIO(flac[row["place"]:row["place"] + row["bytes"]].tobytes()), dtype="int16")[0]
    assert len(sound) == row["length"], row["name"]
    return sound.astype(np.float32) / 32768


class Speech:
    def __init__(self, encode, english: str = "english", more: bool = False):
        """more: also the sentences of AISHELL-1 that were added for the laptop (scripts/fetch_aishell.py), kept as FLAC."""
        table = read_json(DATA / "speech" / "train.json")
        if more:
            table += read_json(DATA / "speech" / "more.json")
            self.flac = np.memmap(DATA / "speech" / "more.flac", dtype=np.uint8, mode="r")
        for row in table:
            row["tokens"] = encode(row["text"])
        self.table = [row for row in table if row["tokens"]]
        self.left_out = len(table) - len(self.table)
        self.mandarin = len(self.table)
        self.table += read_json(DATA / "speech" / f"{english}.json")  # their labels are the start's own pieces (large/english.py)
        self.samples = {name: np.memmap(DATA / "speech" / f"{name}.pcm", dtype=np.int16, mode="r") for name in ("train", "english")}

    def read(self, i: int) -> np.ndarray:
        row = self.table[i]
        if "bytes" in row:
            return unpack(self.flac, row)
        samples = self.samples["train" if i < self.mandarin else "english"]
        return samples[row["start"]:row["start"] + row["length"]].astype(np.float32) / 32768

    def batches(self, seconds: float, passes: int = 1) -> list[list[int]]:
        """Passes over the Mandarin sentences, each in another order. After every 39 batches comes one with English words; those few are heard again and again."""
        out, english, turn = [], [], 0
        for batch in (b for k in range(passes) for b in self.sorted_batches(range(self.mandarin), seconds, 1000 * k)):
            out.append(batch)
            if self.mandarin < len(self.table) and len(out) % ENGLISH_EVERY == ENGLISH_EVERY - 1:
                if not english:
                    turn += 1
                    english = self.sorted_batches(range(self.mandarin, len(self.table)), seconds, turn)
                out.append(english.pop())
        return out

    def sorted_batches(self, rows, seconds: float, turn: int) -> list[list[int]]:
        """Sentences of like length together, at most `seconds` of sound with the padding, in one fixed random order."""
        rng, rows = np.random.default_rng([SEED, 0, turn]), np.array(rows)
        lengths = {int(i): self.table[i]["length"] / RATE for i in rows}
        out, batch, longest = [], [], 0.0
        for i in rows[np.argsort(np.array(list(lengths.values())) * rng.uniform(0.9, 1.1, len(rows)))].tolist():
            longest_then = max(longest, lengths[i])
            if batch and longest_then * (len(batch) + 1) > seconds:
                out.append(batch)
                batch, longest_then = [], lengths[i]
            batch.append(int(i))
            longest = longest_then
        out.append(batch)
        return [out[i] for i in rng.permutation(len(out))]


class Noise(second.Noise):
    """The recordings of the second version, played at other speeds; wind with gusts; and other people's voices."""

    def __init__(self, speech: Speech, recipe: str = "first"):
        super().__init__()
        self.recipe = RECIPES[recipe]
        # Street traffic lies in the same file as the places, but the mixture of the first session did not have it.
        self.tables["traffic"] = [r for r in self.tables["places"] if r[0].startswith("STRAFFIC")]
        self.tables["places"] = [r for r in self.tables["places"] if not r[0].startswith("STRAFFIC")]
        self.samples["traffic"] = self.samples["places"]
        assert self.tables["traffic"] or "traffic" not in self.recipe["kinds"], "the street traffic is missing"
        made = [r for r in self.tables["wind"] if r[0].startswith("made")]
        self.tables["made"], self.tables["wind"] = made, [r for r in self.tables["wind"] if not r[0].startswith("made")]
        self.samples["made"] = self.samples["wind"]
        self.speech = speech

    def crowd(self, length: int, rng) -> np.ndarray:
        """Several people talking at once, all from the training sentences."""
        out = np.zeros(length, dtype=np.float32)
        for _ in range(int(rng.integers(CROWD[0], CROWD[1] + 1))):
            talk = self.speech.read(int(rng.integers(len(self.speech.table))))
            level = float(np.sqrt(np.mean(talk**2)))
            if level > 1e-4:
                talk = np.tile(talk, int(np.ceil(length / len(talk))) + 1)[int(rng.integers(len(talk))):][:length]
                out += talk / level * 10 ** (rng.uniform(-6, 0) / 20)
        return out

    @staticmethod
    def gusts(length: int, rng) -> np.ndarray:
        """A slow random change of loudness, one new value about every second."""
        points = max(2, int(length / RATE / rng.uniform(0.5, 2.0)) + 1)
        return 10 ** (np.interp(np.linspace(0, points - 1, length), np.arange(points), rng.uniform(-GUST / 2, GUST / 2, points)) / 20)

    def _one(self, kind: str, length: int, rng) -> np.ndarray:
        if kind == "voices":
            noise = self.crowd(length, rng)
        else:
            source = "made" if kind == "wind" and self.tables["made"] and rng.random() < MADE_WIND else kind
            speed = rng.uniform(*SPEED)
            piece = self.piece(source, int(np.ceil(length * speed)) + 1, rng)
            noise = self.tilt(np.interp(np.arange(length) * speed, np.arange(len(piece)), piece).astype(np.float32), rng)
            if kind == "wind":
                noise = (noise * self.gusts(length, rng)).astype(np.float32)
        return noise / np.sqrt(np.mean(noise**2) + 1e-12)

    def add(self, voice: np.ndarray, rng) -> np.ndarray:
        kinds = self.recipe["kinds"]
        kind = rng.choice(list(kinds), p=list(kinds.values()))
        noise = self._one(kind, len(voice), rng)
        if rng.random() < SECOND_NOISE:
            other = rng.choice([k for k in kinds if k != kind])
            noise = noise + self._one(other, len(voice), rng) * 10 ** (-rng.uniform(0, 10) / 20)
            noise = noise / np.sqrt(np.mean(noise**2))
        strength = (HARD_RANGES if self.recipe["hard"] and rng.random() < self.recipe["hard"] else RANGES)[kind]
        return voice + noise * np.sqrt(speech_power(voice) / 10 ** (rng.uniform(*strength) / 10))


def make_batch(speech: Speech, noise: Noise, rows: list[int], number: int, noisy_share: float = NOISY_SHARE) -> dict:
    """Sound with zeros after each sentence's end, the same sound without the noise, which sentences have noise, the lengths, and the labels."""
    rng = np.random.default_rng([SEED, 1, number])
    audio = np.zeros((len(rows), max(speech.table[i]["length"] for i in rows)), dtype=np.float32)
    clean, noisy = np.zeros_like(audio), np.zeros(len(rows), dtype=bool)
    for k, i in enumerate(rows):
        voice = speech.read(i) * 10 ** (rng.uniform(*GAIN) / 20)
        clean[k, :len(voice)] = voice * min(1.0, 0.99 / (float(np.abs(voice).max()) + 1e-9))
        noisy[k] = rng.random() < noisy_share
        if noisy[k]:
            voice = noise.add(voice, rng)
        peak = float(np.abs(voice).max())
        audio[k, :len(voice)] = voice * (0.99 / peak) if peak > 0.99 else voice
    return {"audio": audio, "clean": clean, "noisy": noisy, "samples": np.array([speech.table[i]["length"] for i in rows]), "tokens": [speech.table[i]["tokens"] for i in rows]}


def stream(speech: Speech, noise: Noise, batches: list[list[int]], first: int, last: int, ahead: int = 6, noisy_share: float = NOISY_SHARE):
    """Batches number first to last - 1, made ahead in a second thread."""
    waiting: queue.Queue = queue.Queue(maxsize=ahead)

    def work():
        try:
            for number in range(first, last):
                waiting.put((number, make_batch(speech, noise, batches[number], number, noisy_share)))
            waiting.put(None)
        except BaseException as error:  # shown where the training can see it
            waiting.put(error)

    threading.Thread(target=work, daemon=True).start()
    while (item := waiting.get()) is not None:
        if isinstance(item, BaseException):
            raise item
        yield item
