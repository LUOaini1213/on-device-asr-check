"""Our features against the ones sherpa-onnx uses. Skipped where the heavy packages are missing."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
knf = pytest.importorskip("kaldi_native_fbank")

from tune.features import Fbank  # noqa: E402


def reference(sound):
    options = knf.FbankOptions()
    options.frame_opts.dither = 0
    options.frame_opts.snip_edges = False
    options.frame_opts.samp_freq = 16000
    options.mel_opts.num_bins = 80
    options.mel_opts.high_freq = -400
    fbank = knf.OnlineFbank(options)
    fbank.accept_waveform(16000, sound.tolist())
    fbank.input_finished()
    return np.stack([fbank.get_frame(i) for i in range(fbank.num_frames_ready)])


def test_two_clips_of_different_length_match_kaldi():
    rng = np.random.default_rng(1)
    sounds = [np.cumsum(rng.normal(size=n)) for n in (16037, 9911)]
    sounds = [(s / np.abs(s).max() * 0.4).astype(np.float32) for s in sounds]
    batch = torch.zeros(2, 16037)
    for row, sound in zip(batch, sounds):
        row[:len(sound)] = torch.from_numpy(sound)
    ours, counts = Fbank()(batch, torch.tensor([len(s) for s in sounds]))
    for row, count, sound in zip(ours, counts, sounds):
        want = reference(sound)
        assert count == len(want)
        assert np.abs(row[:count].numpy() - want).max() < 0.02
        assert np.abs(row[:count].numpy() - want).mean() < 0.001
