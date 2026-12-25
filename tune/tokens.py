"""Text to token numbers and back.

The 2026 model has a piece for every common Chinese character. Its texts begin with the piece "▁", which stands for a
space. The 2025 model has 1,000 pieces of UTF-8 bytes, so every character can be written although most are not a piece
of their own. Bytes are shown as printable characters, the table is the one of the icefall recipes
(k2-fsa/icefall, icefall/byte_utils.py, Apache-2.0).
"""
import re
from functools import lru_cache

from asrcheck.textnorm import HAN
from tune.paths import MODELS

START = "small2026"

PRINTABLE = [*range(256, 288), *range(32, 127), *range(288, 306), *range(308, 319), *range(321, 329),
             *range(330, 383), *range(384, 423)]
TO_CHAR = {byte: chr(code) for byte, code in enumerate(PRINTABLE)}
TO_BYTE = {char: byte for byte, char in TO_CHAR.items()}
SPACE = "▁"


def to_printable(text: str) -> str:
    """One space between Chinese characters, as in training, then each character as its bytes."""
    spaced = re.sub(f"([{HAN}〇])", r" \1 ", text)
    return " ".join("".join(TO_CHAR[b] for b in word.encode("utf-8")) for word in spaced.split())


def from_pieces(pieces: list[str]) -> str:
    """Join pieces to text. Spaces between Chinese characters are dropped, as sherpa-onnx does."""
    data = bytes(TO_BYTE.get(c, 32) for c in "".join(pieces).replace(SPACE, " "))
    text = data.decode("utf-8", errors="ignore").strip()
    return re.sub(f"(?<=[{HAN}〇]) (?=[{HAN}〇])", "", text)


@lru_cache(maxsize=1)
def _pieces():
    import sentencepiece

    return sentencepiece.SentencePieceProcessor(model_file=str(MODELS / "small2025" / "bbpe.model"))


@lru_cache(maxsize=1)
def _characters() -> tuple[dict[str, int], list[str]]:
    lines = (MODELS / "small2026" / "tokens.txt").read_text(encoding="utf-8").splitlines()
    names = [line.rsplit(" ", 1)[0] for line in lines]
    assert [int(line.rsplit(" ", 1)[1]) for line in lines] == list(range(len(names)))
    return {name: i for i, name in enumerate(names)}, names


def encode(text: str, family: str = START) -> list[int] | None:
    """None when a character is not in the vocabulary."""
    if family == "small2025":
        return _pieces().encode(to_printable(text))
    numbers, _ = _characters()
    ids = [numbers.get(c) for c in SPACE + text]
    return None if None in ids else ids


def decode(ids: list[int], family: str = START) -> str:
    if family == "small2025":
        return from_pieces([_pieces().id_to_piece(int(i)) for i in ids])
    return "".join(_characters()[1][int(i)] for i in ids).replace(SPACE, " ").strip()
