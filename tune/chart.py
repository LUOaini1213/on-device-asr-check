"""The chart of the second version for the README, a plain picture: three noises, three strengths, three models.

Colours are checked for colour blindness and for contrast on white. The same figures stand in the table below the chart.
"""
SERIES = {"published-int8": ("As published", "#7a5cc4"), "control-int8": ("Trained without noise", "#d97706"), "trained-int8": ("Trained with noise", "#0a8f76")}
PANELS = {"street": ("Street", ("+5 dB", "-5 dB")), "metro": ("Metro", ("+5 dB", "-5 dB")), "wind": ("Wind", ("-5 dB", "-15 dB"))}
INK, SOFT, GRID, SURFACE = "#191919", "#5c5c5c", "#e4e4e4", "#ffffff"
WIDTH, HEIGHT, LEFT, TOP, BOTTOM, GAP = 270, 270, 46, 44, 48, 16


def text(x: float, y: float, words: str, size: int = 12, colour: str = SOFT, anchor: str = "start", weight: int = 400) -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{colour}">{words}</text>'


def ceiling(rates: dict) -> int:
    """The top of the shared axis in tens of percent."""
    highest = max(rates[m][c]["high"] for m in SERIES for c in ("quiet", *(f"{n}_{level}" for n in PANELS for level in ("mild", "strong"))))
    return int(highest * 10 - 1e-9) + 1


def panel(rates: dict, noise: str, shift: float, tens: int, first: bool) -> str:
    title, levels = PANELS[noise]

    def y(value: float) -> float:
        return TOP + (HEIGHT - TOP - BOTTOM) * (1 - value * 10 / tens)

    parts = [text(shift, 20, f"{title} noise", 15, INK, weight=600)]
    for tick in range(tens + 1):
        parts.append(f'<line x1="{shift:.1f}" x2="{shift + WIDTH - GAP:.1f}" y1="{y(tick / 10):.1f}" y2="{y(tick / 10):.1f}" stroke="{GRID}"/>')
        if first:
            parts.append(text(shift - 8, y(tick / 10) + 4, f"{10 * tick}%", anchor="end"))
    xs = [shift + 40 + k * (WIDTH - GAP - 80) / 2 for k in range(3)]
    for x, name, level in zip(xs, ("none", "mild", "strong"), ("", *levels)):
        parts += [text(x, HEIGHT - 28, name, anchor="middle"), text(x, HEIGHT - 12, level, anchor="middle")]
    lines, dots = [], []
    for k, (model, (label, colour)) in enumerate(SERIES.items()):
        cells = [rates[model][c] for c in ("quiet", f"{noise}_mild", f"{noise}_strong")]
        places = [x + (k - 1) * 10 for x in xs]
        path = " ".join(f"{x:.1f},{y(c['cer']):.1f}" for x, c in zip(places, cells))
        lines.append(f'<polyline points="{path}" fill="none" stroke="{colour}" stroke-width="2" stroke-linejoin="round"/>')
        for x, c in zip(places, cells):
            low, middle, high = y(c["low"]), y(c["cer"]), y(c["high"])
            dots.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{low:.1f}" y2="{high:.1f}" stroke="{colour}" stroke-width="1.5"/>'
                        f'<circle cx="{x:.1f}" cy="{middle:.1f}" r="4.5" fill="{colour}" stroke="{SURFACE}" stroke-width="2"><title>{label}: {c["cer"]:.1%}</title></circle>')
    return "".join(parts + lines + dots)


def readme_svg(rates: dict) -> str:
    tens, width, height = ceiling(rates), LEFT + 3 * WIDTH, HEIGHT + 34
    legend, x = [], LEFT + 5
    for label, colour in SERIES.values():
        legend.append(f'<circle cx="{x}" cy="{HEIGHT + 16}" r="5" fill="{colour}"/>{text(x + 11, HEIGHT + 20, label, 13, INK)}')
        x += 44 + 7 * len(label)
    note = text(x, HEIGHT + 20, "Wrong characters. Bars: 95% interval.")
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
            'font-family="system-ui, -apple-system, Segoe UI, sans-serif" role="img" '
            'aria-label="Share of wrong characters in street, metro and wind noise for the published model, the control and the trained model">'
            f'<rect width="100%" height="100%" fill="{SURFACE}"/>'
            + "".join(panel(rates, noise, LEFT + k * WIDTH, tens, k == 0) for k, noise in enumerate(PANELS)) + "".join(legend) + note + "</svg>\n")
