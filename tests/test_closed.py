"""The closed test's program, tried with made-up sounds and texts before the real ones exist on the disk."""
import json
import zipfile

import numpy as np
import pytest
from scipy.io import wavfile

from large import closed, judge, live, sets
from tune.paths import read_json

CLIPS = [r["clip"] for r in read_json(sets.path_of("closed"))]


def test_every_sentence_gets_each_noise_and_the_halves_are_halves():
    rows = closed.draw(CLIPS)
    assert rows == closed.draw(list(reversed(CLIPS)))  # the order of the list does not matter
    assert len(rows) == 750 and {r["noise"] for r in rows} == {"street", "bus", "wind"}
    count = {p: sum(r["part"] == p for r in rows) for p in {r["part"] for r in rows}}
    assert count == {"street junction": 125, "pedestrian areas": 125, "bus": 250, "constant wind": 125, "varying wind": 125}
    used = {r["recording"].removesuffix(".CH5") for r in rows if r["noise"] != "wind"}
    assert used == set(sets.CLOSED_CHIME) | {sets.STREET["closed"][0].removesuffix(".CH5")}  # all of the closed recordings, and no other
    assert all(0 <= r["place"] < 1 for r in rows)


def result(fewer=0.12, high=-0.01, quiet=0.0, mild=0.0, wind=-0.01):
    return {"strong": {"fewer": fewer, "high": high}, "quiet": {"points": quiet}, "mild": {"points": mild}, "wind_strong": {"high": wind}}


@pytest.mark.parametrize("shipped, best, missed", [
    ({}, {"fewer": 0.06}, []), ({"fewer": 0.0999}, {"fewer": 0.06}, ["L1"]), ({"high": 0.0001}, {"fewer": 0.06}, ["L1"]), ({"quiet": 0.0031}, {"fewer": 0.06}, ["L2"]),
    ({"mild": 0.0031}, {"fewer": 0.06}, ["lim"]), ({"wind": 0.0}, {"fewer": 0.06}, ["L3"]), ({}, {"fewer": 0.049}, ["the"]), ({}, {"fewer": 0.06, "high": 0.0}, ["the"])])
def test_each_mark_can_be_missed_alone(shipped, best, missed):
    passed = closed.marks(result(**shipped), result(**best))
    assert [k[: len(missed[0])] if missed else k for k, ok in passed.items() if not ok] == missed


@pytest.fixture(autouse=True)
def nothing_real(tmp_path, monkeypatch):
    """No test here may reach a real recogniser, the real sounds or the folder of the real texts, whatever is broken in the program.
    On 29 December a planted mistake took the lock away, and the test below let a fourth model listen to the closed set."""
    monkeypatch.setattr(live, "engine_of", lambda *a: pytest.fail("let in"))
    monkeypatch.setattr(live, "TEXTS", tmp_path / "texts" / "tuning")
    monkeypatch.setattr(sets, "AUDIO", tmp_path / "audio")


@pytest.mark.parametrize("arguments", [["average3-1.0-int8"], ["main-1-int8"], ["published", "--blank", "1"], ["small-trained"]])
def test_no_other_system_may_listen_to_the_closed_test(monkeypatch, arguments):
    monkeypatch.setattr("sys.argv", ["live", *arguments, "--set", "closed"])
    with pytest.raises(AssertionError, match="three systems only"):
        live.main()


@pytest.fixture
def made_up(tmp_path, monkeypatch):
    """Four sentences and short noises, in place of everything that belongs to the real test."""
    rows = [{"clip": f"thchs-{k:03d}", "sentence": 700 + k, "reference": "今天天气很好我们出去走走"} for k in range(4)]
    data, lists = tmp_path / "data", tmp_path / "lists"
    for folder in (data / "thchs30" / "test", data / "chime3", data / "rwth", lists):
        folder.mkdir(parents=True)
    (lists / "test.json").write_text(json.dumps(rows), encoding="utf-8")
    rng = np.random.default_rng(1)
    for k, r in enumerate(rows):
        wavfile.write(data / "thchs30" / "test" / f"{r['clip']}.wav", 16000, (rng.normal(size=16000 + 100 * k) * 3000).astype(np.int16))
    for name in (sets.STREET["closed"][0], *(f"{s}.CH5" for s in sets.CLOSED_CHIME)):
        wavfile.write(data / "chime3" / f"{name}.wav", 16000, (rng.normal(size=48000) * 500).astype(np.int16))
    with zipfile.ZipFile(data / "rwth" / "wind_noise_database.zip", "w") as z:
        for name in closed.BOOTH.values():
            wavfile.write(tmp_path / "w.wav", 16000, (rng.normal(size=48000) * 500).astype(np.int16))
            z.write(tmp_path / "w.wav", name)
    for module, name, value in ((closed, "DATA", data), (sets, "LISTS", lists), (sets, "AUDIO", tmp_path / "audio"), (closed, "OUT", tmp_path / "out"), (judge, "WORK", tmp_path), (judge, "RESULTS", tmp_path)):
        monkeypatch.setattr(module, name, value)
    return tmp_path, rows


def test_the_whole_way_with_made_up_sounds_and_only_once(made_up, capsys):
    folder, rows = made_up
    closed.mix()
    files = sets.recordings("closed")
    assert len(files) == 28 and all(p.exists() for _, _, p in files) and "english" not in {c for c, _, _ in files}
    for r in read_json(folder / "lists" / "mixing_closed.json"):  # the strength is really the one that is written down
        quiet, mixed = (wavfile.read(folder / "audio" / "closed" / c / f"{r['clip']}.wav")[1].astype(float) for c in ("quiet", r["condition"]))
        scale = float(quiet @ mixed / (quiet @ quiet))
        noise = mixed - scale * quiet
        assert 10 * np.log10(scale**2 * (quiet**2).mean() / (noise**2).mean()) == pytest.approx(r["snr_db"], abs=0.8)
    texts = folder / "work" / "v3" / "texts" / "closed"
    texts.mkdir(parents=True)
    for system, lost in ((closed.SHIPPED, 6), (closed.BEST, 5), (closed.OURS, 3)):
        lines = [{"condition": c, "clip": k, "text": rows[0]["reference"][: None if c == "quiet" else -lost if c.endswith("strong") else -1]} for c, k, _ in files]
        (texts / f"{system}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")
    closed.judge()
    kept = json.loads((folder / "out" / "result.json").read_text(encoding="utf-8"))
    assert kept["against the file as shipped"]["strong"]["fewer"] == pytest.approx(0.5) and kept["against the file with its best setting"]["strong"]["fewer"] == pytest.approx(0.4)
    assert all(kept["marks"].values()) and "MISSED" not in capsys.readouterr().out
    with pytest.raises(AssertionError, match="already"):
        closed.judge()
