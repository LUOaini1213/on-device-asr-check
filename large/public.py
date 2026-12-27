"""The publisher's own code for X-ASR, used as it is, and the public training state.

    python -m large.public state C:/some/pretrained.pt     # takes weights and settings out of the 2.56 GB training state
    python -m large.public base C:/some/pretrained.pt      # the 639 MB base file becomes the start; the training state is kept as state.pt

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
BASE_STEPS = {"chunk_size": "8,24,48,96,-1", "left_context_frames": "96,128,256,-1"}  # X-ASR-zh-en/zipformer/README.md
SETTLED = 100000.0  # tells the model that its early training phase, with its extra dropout, is over


def use_public_code() -> None:
    for folder in (ICEFALL, CODE):
        assert folder.is_dir(), f"{folder} is missing"
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))


def read(path) -> dict:
    """Weights and plain values only; nothing in the file is executed."""
    with torch.serialization.safe_globals([pathlib.PosixPath, pathlib.PurePosixPath]):
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def take_out(path) -> None:
    """Keep the weights of the last step, the running average and the settings; leave out the state of the optimiser."""
    state = read(path)
    plain = {k: v for k, v in state.items() if isinstance(v, (int, float, str, bool))}
    START.parent.mkdir(parents=True, exist_ok=True)
    for name, key in (("start.pt", "model"), ("average.pt", "model_avg")):
        torch.save({"model": {k: v.float().clone() for k, v in state[key].items()}, "settings": plain}, START.with_name(name))
    print({k: plain[k] for k in ("batch_idx_train", "chunk_size", "left_context_frames", "vocab_size", "enable_musan", *SHAPE)})


def take_base(path) -> None:
    """The publisher's base file has weights but no settings. Its shape is that of the training state; its steps are in the publisher's README."""
    other = START.with_name("state.pt")
    if not other.exists():
        START.rename(other)
    settings = {**torch.load(other, map_location="cpu", weights_only=True)["settings"], **BASE_STEPS}
    state = read(path)
    print("the file holds", {k: type(v).__name__ for k, v in state.items()} if len(state) < 20 else f"{len(state)} tables")
    model = {k: v.float().clone() for k, v in state.get("model", state).items()}
    torch.save({"model": model, "settings": {k: v for k, v in settings.items() if k in (*SHAPE, *BASE_STEPS, "vocab_size", "context_size")}}, START)
    load(START)
    print(len(model), "tables,", round(sum(v.numel() for v in model.values()) / 1e6, 2), "million weights, fit the model")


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
    parser.add_argument("kind", choices=("state", "base"))
    parser.add_argument("file")
    args = parser.parse_args()
    {"state": take_out, "base": take_base}[args.kind](args.file)
