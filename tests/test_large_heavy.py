"""Parts of the third version that need PyTorch: the small copy of a run, the rate, the steps while listening."""
import random

import pytest

torch = pytest.importorskip("torch")

from large import carry, keep, train  # noqa: E402


def test_the_small_copy_gives_the_weights_back_within_half_a_step_of_its_scale(tmp_path):
    torch.manual_seed(1)
    start = {"a": torch.randn(6, 40), "b": torch.randn(7), "c": torch.randn(2, 3, 5), "d": torch.tensor(0.3)}
    now = {k: v + 1e-3 * torch.randn_like(v) for k, v in start.items()}
    back = carry.unpack(carry.pack(now, start), start)
    for key in start:
        step = (now[key] - start[key]).abs().max() / 127
        assert back[key].shape == start[key].shape and (back[key] - now[key]).abs().max() <= 0.51 * step + 1e-7
    assert torch.equal(carry.unpack(carry.pack(start, start), start)["a"], start["a"])
    path = tmp_path / "carry.pt"
    torch.save(carry.pack(now, start), path)
    carry.split(path, tmp_path / "pieces", 1)
    before = path.read_bytes()
    path.unlink()
    carry.join(tmp_path / "pieces", path)
    assert path.read_bytes() == before


def test_kept_weights_come_back_and_untouched_tables_are_left_out(tmp_path, monkeypatch):
    torch.manual_seed(2)
    start = {"a": torch.randn(50, 40), "decoder": torch.randn(9)}
    now = {"a": start["a"] + 1e-3 * torch.randn(50, 40), "decoder": start["decoder"].clone()}
    for name, value in (("start", start), ("now", now)):
        torch.save({"model": value}, tmp_path / f"{name}.pt")
    monkeypatch.setattr(keep, "START", tmp_path / "start.pt")
    keep.pack(tmp_path / "now.pt", tmp_path / "change.pt")
    assert list(torch.load(tmp_path / "change.pt")) == ["a"]
    keep.unpack(tmp_path / "change.pt", tmp_path / "back.pt")
    back = torch.load(tmp_path / "back.pt")["model"]
    assert torch.equal(back["decoder"], start["decoder"]) and (back["a"] - now["a"]).abs().max() < 2e-6


def test_a_damaged_piece_is_noticed(tmp_path):
    (tmp_path / "carry.pt").write_bytes(bytes(range(256)) * 9000)
    carry.split(tmp_path / "carry.pt", tmp_path / "p", 1)
    piece = tmp_path / "p" / "carry-001.bin"
    piece.write_bytes(b"x" + piece.read_bytes()[1:])
    with pytest.raises(AssertionError):
        carry.join(tmp_path / "p", tmp_path / "carry.pt")


def test_the_rate_climbs_falls_to_a_tenth_and_climbs_again_after_a_move():
    rates = [train.rate_at(s, 1000, 1.0, s) for s in range(1001)]
    assert rates[0] == pytest.approx(0.1) and max(rates) == pytest.approx(1, abs=0.02) and rates[-1] == pytest.approx(0.1)
    assert all(a >= b for a, b in zip(rates[60:], rates[61:]))
    assert train.rate_at(500, 1000, 1.0, 0) < 0.12 * train.rate_at(500, 1000, 1.0, 100)


@pytest.mark.parametrize("steps,memory", [("8,24,48,96,-1", "96,128,256,-1"), ("16,32,64,96,-1", "64,128,256,-1")])
def test_half_of_the_batches_use_480_ms_and_the_memory_is_always_allowed(steps, memory):
    settings, rng = {"chunk_size": steps, "left_context_frames": memory}, random.Random(3)
    drawn = [train.draw_step(rng, settings) for _ in range(4000)]
    assert 0.46 < sum(s == train.MAIN_STEP for s, _ in drawn) / len(drawn) < 0.54
    assert {s for s, _ in drawn} == {int(s) for s in steps.split(",")} | {train.MAIN_STEP}
    assert all(m == -1 or s == -1 or max(m // s, 1) * s >= train.LEAST_LEFT for s, m in drawn)
