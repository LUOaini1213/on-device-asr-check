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


# --- second session --------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tiny():
    """Two copies of a very small model of the publisher's kind, and a batch of made-up features. Needs k2 and the publisher's code."""
    pytest.importorskip("k2")
    from large import public

    if not public.CODE.is_dir() or not public.ICEFALL.is_dir():
        pytest.skip("the publisher's code is not here")
    settings = dict(num_encoder_layers="1,1,1,1,1,1", downsampling_factor="1,2,4,8,4,2", feedforward_dim="64,64,96,96,96,64", num_heads="2,2,2,4,2,2",
                    encoder_dim="48,48,64,64,64,48", query_head_dim="8", value_head_dim="6", pos_head_dim="4", pos_dim=48, encoder_unmasked_dim="32,32,48,48,48,32",
                    cnn_module_kernel="31,31,15,15,15,31", decoder_dim=64, joiner_dim=64, causal=True, chunk_size="24", left_context_frames="128", vocab_size=50, context_size=2)
    torch.manual_seed(4)
    model, other = public.build(settings), public.build(settings)
    other.load_state_dict(model.state_dict())
    x, lengths = torch.randn(4, 300, 80), torch.tensor([300, 280, 260, 200])
    return model.eval(), other.eval(), x, lengths, [[5, 6, 7], [8, 9], [10, 11, 12, 13], [14]]


def test_the_loss_written_out_here_is_the_publishers(tiny):
    model, _, x, lengths, tokens = tiny
    mine, _ = train.near_the_start(model, None, x, lengths, tokens, torch.tensor([0, 2]), 0.0)
    theirs, _ = train.losses(model, x, lengths, tokens)
    assert float(mine) == pytest.approx(float(theirs), rel=1e-5)


@pytest.mark.parametrize("rows", [[0, 2], [2, 3], [3]])  # with and without the longest sentence of the batch
def test_nearness_is_zero_for_the_start_itself(tiny, rows):
    model, start, x, lengths, tokens = tiny
    plain, _ = train.near_the_start(model, start, x, lengths, tokens, torch.tensor(rows), 0.0)
    same, _ = train.near_the_start(model, start, x, lengths, tokens, torch.tensor(rows), 5.0)
    assert float(same) == pytest.approx(float(plain), rel=1e-3)


def test_nearness_grows_when_the_weights_move(tiny):
    model, start, x, lengths, tokens = tiny
    with torch.no_grad():
        weight = model.encoder_embed.out.weight
        before = weight.clone()
        weight += 0.3 * torch.randn_like(weight) * weight.std()
    moved_plain, _ = train.near_the_start(model, start, x, lengths, tokens, torch.tensor([0, 2]), 0.0)
    moved, _ = train.near_the_start(model, start, x, lengths, tokens, torch.tensor([0, 2]), 5.0)
    none, _ = train.near_the_start(model, start, x, lengths, tokens, torch.tensor([], dtype=torch.long), 5.0)
    with torch.no_grad():
        weight.copy_(before)
    assert float(moved) > float(moved_plain) + 0.01 and float(none) == pytest.approx(float(moved_plain), rel=1e-5)


def test_ctc_pieces_are_written_once_and_blanks_not_at_all():
    from large import small

    assert small.collapse([0, 5, 5, 0, 5, 6, 6, 0, 0]) == [5, 5, 6] and small.collapse([0, 0]) == [] and small.collapse([]) == []


def test_eight_bits_for_each_row_keep_nearly_all_of_the_movement(tmp_path, monkeypatch, capsys):
    torch.manual_seed(6)
    start = {"a": torch.randn(80, 60), "b": torch.randn(60)}
    now = {k: v + 1e-3 * torch.randn_like(v) for k, v in start.items()}
    for name, value in (("start", start), ("now", now)):
        torch.save({"model": value}, tmp_path / f"{name}.pt")
    monkeypatch.setattr(keep, "START", tmp_path / "start.pt")
    keep.pack8(tmp_path / "now.pt", tmp_path / "c.pt")
    assert float(capsys.readouterr().out.split("of which ")[1].split("%")[0]) < 1.5
    keep.unpack(tmp_path / "c.pt", tmp_path / "back.pt")
    back = torch.load(tmp_path / "back.pt")["model"]
    assert all((back[k] - now[k]).abs().max() < 2e-5 for k in now)


def test_the_base_file_brings_no_settings_so_all_of_them_are_in_the_code():
    """On a new machine there is no training state to copy them from; the setup of 29 December stopped there."""
    pytest.importorskip("k2")
    from large import public

    assert set(public.SHAPE) <= set(public.BASE)
    assert {"chunk_size", "left_context_frames", "vocab_size", "context_size"} <= set(public.BASE)
