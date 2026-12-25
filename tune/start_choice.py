"""Write down which published model is trained, by the rule of the design (section 13), from the saved tuning outputs.

    python -m tune.start_choice       # results/v2/start_choice.json
"""
from tune.listen import rates
from tune.paths import RESULTS, write_json

FILES = {"2025, 32-bit": "start-2025-fp32", "2026, 32-bit": "start-2026-fp32",
         "2025, 8-bit as published": "start-2025-int8", "2026, 8-bit as published": "start-2026-int8"}


def main() -> None:
    table = {label: {k: round(v, 5) for k, v in rates(name, "tuning").items()} for label, name in FILES.items()}
    chosen = min(("2025", "2026"), key=lambda year: table[f"{year}, 32-bit"]["strong"])
    write_json(RESULTS / "start_choice.json", {"rule": "fewer errors in the three strong noises, 32-bit, 640 ms steps", "chosen": chosen, "rates": table})
    print(chosen)


if __name__ == "__main__":
    main()
