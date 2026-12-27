"""The publisher's own code for X-ASR, used as it is, and the public training state.

    python -m large.public C:/some/pretrained.pt     # takes weights and settings out of the 2.56 GB state

The code is fetched at a fixed commit (scripts/fetch_xasr.py). Two folders have to be known:
XASR_CODE, the publisher's folder "zipformer", and ICEFALL, a copy of the icefall repository.
"""
import argparse
import os
import pathlib
import sys

import torch

from tune.paths import MODELS, WORK

CODE = pathlib.Path(os.environ.get("XASR_CODE", WORK / "code" / "xasr" / "zipformer"))
ICEFALL = pathlib.Path(os.environ.get("ICEFALL", WORK / "code" / "icefall"))
BPE = CODE.parent / "data" / "lang_5000" / "bpe.model"
TOKENS = CODE.parent / "data" / "lang_5000" / "tokens.txt"
START = MODELS / "xasr" / "start.pt"
SHAPE = ("num_encoder_layers", "downsampling_factor", "feedforward_dim", "num_heads", "encoder_dim", "query_head_dim", "value_head_dim",
         "pos_head_dim", "pos_dim", "encoder_unmasked_dim", "cnn_module_kernel", "decoder_dim", "joiner_dim", "causal")
SETTLED = 100000.0  # tells the model that its early training phase, with its extra dropout, is over


def use_public_code() -> None:
    for folder in (ICEFALL, CODE):
        assert folder.is_dir(), f"{folder} is missing"
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))


def take_out(path) -> None:
    """Keep the weights of the last step, the running average and the settings; leave out the state of the optimiser."""
    with torch.serialization.safe_globals([pathlib.PosixPath, pathlib.PurePosixPath, pathlib._local.PosixPath] if hasattr(pathlib, "_local")
                                          else [pathlib.PosixPath, pathlib.PurePosixPath]):
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    plain = {k: v for k, v in state.items() if isinstance(v, (int, float, str, bool))}
    START.parent.mkdir(parents=True, exist_ok=True)
    for name, key in (("start.pt", "model"), ("average.pt", "model_avg")):
        torch.save({"model": {k: v.float().clone() for k, v in state[key].items()}, "settings": plain}, START.with_name(name))
    print({k: plain[k] for k in ("batch_idx_train", "chunk_size", "left_context_frames", "vocab_size", "enable_musan", *SHAPE)})


def build(settings: dict, chunks: str | None = None, left: str | None = None):
    """An empty model of the stored shape. chunks: the steps it may draw while training, or the one it listens with."""
    use_public_code()
    from icefall.utils import AttributeDict
    from train import get_model, get_params

    params = get_params()
    params.update({k: settings[k] for k in SHAPE})
    params.update(chunk_size=chunks or settings["chunk_size"], left_context_frames=left or settings["left_context_frames"],
                  vocab_size=settings["vocab_size"], blank_id=0, context_size=settings["context_size"], use_transducer=True, use_ctc=False)
    return get_model(AttributeDict(params))


def load(path=START, chunks: str | None = None, left: str | None = None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = build(state["settings"], chunks, left)
    model.load_state_dict(state["model"], strict=True)
    return model, state["settings"]


def words():
    """The publisher's list of characters and pieces, as a sentencepiece model."""
    import sentencepiece

    out = sentencepiece.SentencePieceProcessor()
    out.load(str(BPE))
    return out


def encode(text: str, pieces) -> list[int] | None:
    """Characters as the publisher feeds them, one by one. None if one of them is not in the list."""
    ids = pieces.encode(" ".join(text))
    return None if not ids or pieces.unk_id() in ids else ids


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("state")
    take_out(parser.parse_args().state)
