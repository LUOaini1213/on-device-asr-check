"""Why is the gain as large as it is, and not larger? Asked on development recordings only, never on the new test.

    python -m tune.diagnose mix                       # four sets of mixes: known or new sentences, known or new noise
    python -m tune.diagnose listen NAME=MODEL.onnx …  # every model hears all four
    python -m tune.diagnose report                    # results/v2/diagnosis.json

"Known" sentences are 93 FLEURS recordings from the training list, "new" ones are the tuning sentences. "Known" noise comes from the
recordings used in training, "new" noise from those kept for tuning. If the model gained much on known sentences and little on
new ones, it needs more speech. If it gained much on known noise and little on new noise, it needs more kinds of noise.
"""
import sys

import numpy as np

from asrcheck.mixing import add_noise, read, save
from asrcheck.scoring import cer, count, paired_difference, resamples
from asrcheck.textnorm import normalise
from tune.data import Noise
from tune.listen import load
from tune.noises import AUDIO, tracks
from tune.paths import DATA, LISTS, RESULTS, RUNS, read_json, write_json

SEED = 20270102
CLIPS = 93
STRENGTH = {"places": -5, "points": -5, "wind": -15, "street": -5, "metro": -5}
KNOWN_NOISE, NEW_NOISE = ("places", "points", "wind"), ("street", "metro", "wind")
FOLDER = AUDIO / "diagnose"


def known_sentences() -> list[dict]:
    """One recording each of 93 training sentences, read from the packed training speech."""
    table = [r for r in read_json(DATA / "speech" / "train.json") if r["corpus"] == "fleurs"]
    first = {}
    for row in table:
        first.setdefault(row["text"], row)
    rows = list(first.values())
    return [rows[i] for i in np.random.default_rng(SEED).permutation(len(rows))[:CLIPS]]


def voices() -> dict[str, list[tuple[str, np.ndarray, str]]]:
    samples = np.memmap(DATA / "speech" / "train.pcm", dtype=np.int16, mode="r")
    known = [(f"known-{k:03d}", samples[r["start"]:r["start"] + r["length"]] / 32768, r["text"]) for k, r in enumerate(known_sentences())]
    new = [(c["clip"], read(AUDIO / "tuning" / "quiet" / f"{c['clip']}.wav"), c["reference"]) for c in read_json(LISTS / "tuning.json")]
    return {"known": known, "new": new}


def mix() -> None:
    noise, fresh, said = Noise(), tracks("tuning"), {}
    for sentences, clips in voices().items():
        for number, (name, voice, text) in enumerate(clips):
            said[name] = text
            save(FOLDER / f"{sentences}-quiet" / f"{name}.wav", voice)
            for k, kind in enumerate(KNOWN_NOISE):
                rng = np.random.default_rng([SEED, number, k, 0])
                save(FOLDER / f"{sentences}-known-{kind}" / f"{name}.wav", add_noise(voice, noise.piece(kind, len(voice), rng).astype(np.float64), STRENGTH[kind])[0])
            for k, kind in enumerate(NEW_NOISE):
                rng = np.random.default_rng([SEED, number, k, 1])
                _, track = fresh[kind][rng.integers(len(fresh[kind]))]
                start = int(rng.integers(len(track) - len(voice)))
                save(FOLDER / f"{sentences}-new-{kind}" / f"{name}.wav", add_noise(voice, track[start:start + len(voice)], STRENGTH[kind])[0])
    write_json(FOLDER / "said.json", said)


def listen(name: str, path: str) -> None:
    engine, texts = load("ctc", path), {}
    for file in sorted(FOLDER.glob("*/*.wav")):
        texts[f"{file.parent.name}/{file.stem}"] = engine.transcribe(read(file))["text"]
    write_json(RUNS / "diagnose" / f"{name}.json", texts)
    print(name, len(texts), flush=True)


def report() -> None:
    said = {k: normalise(v) for k, v in read_json(FOLDER / "said.json").items()}
    errors = {}
    for path in sorted((RUNS / "diagnose").glob("*.json")):
        errors[path.stem] = {k: count(said[k.split("/")[1]], normalise(t))["errors"] for k, t in read_json(path).items()}
    out = {}
    for sentences in ("known", "new"):
        clips = sorted(k for k in said if k.startswith("known-") == (sentences == "known"))
        units, draws = np.array([len(said[c]) for c in clips]), resamples(len(clips), 5000, SEED)
        for label, folders in (("quiet", [f"{sentences}-quiet"]), ("known noise", [f"{sentences}-known-{k}" for k in KNOWN_NOISE]),
                               ("new noise", [f"{sentences}-new-{k}" for k in NEW_NOISE])):
            mean = {m: np.mean([[e[f"{f}/{c}"] for c in clips] for f in folders], axis=0) for m, e in errors.items()}
            cell = {m: round(cer(v, units), 4) for m, v in mean.items()}
            for m, v in mean.items():
                if m != "published":
                    gap, low, high = paired_difference(v, mean["published"], units, draws)
                    cell[f"{m} minus published"] = [round(x, 4) for x in (gap, low, high)]
                    cell[f"{m}, share fewer"] = round(float(1 - v.sum() / mean["published"].sum()), 3)
            out[f"{sentences} sentences, {label}"] = cell
    write_json(RESULTS / "diagnosis.json", out)
    for k, v in out.items():
        print(k, v)


if __name__ == "__main__":
    if sys.argv[1] == "listen":
        for item in sys.argv[2:]:
            listen(*item.split("=", 1))
    else:
        {"mix": mix, "report": report}[sys.argv[1]]()
