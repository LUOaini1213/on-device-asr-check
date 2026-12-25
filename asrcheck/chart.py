"""The noise chart, drawn once as SVG: with fixed colours for the README, with page colours for the web page."""

MODELS = {"whisper-small-int8": "Whisper small", "zipformer-int8": "Zipformer, streaming", "conformer-int8": "Conformer"}
STEPS = {"none": "no noise added", "mild": "mild, +5 dB", "strong": "strong, -5 dB"}
FIXED = {"surface": "#ffffff", "ink": "#191919", "soft": "#5c5c5c", "grid": "#e4e4e4",
         "whisper-small-int8": "#f47230", "zipformer-int8": "#257de0", "conformer-int8": "#00b894"}
PAGE = {"surface": "var(--surface)", "ink": "var(--ink)", "soft": "var(--soft)", "grid": "var(--grid)",
        "whisper-small-int8": "var(--whisper)", "zipformer-int8": "var(--zipformer)", "conformer-int8": "var(--conformer)"}
WIDTH, HEIGHT = 380, 300
LEFT, RIGHT, TOP, BOTTOM = 44, 20, 40, 34


def ceiling(rates: dict) -> float:
    """The top of the shared axis: the next full 10% above the highest interval."""
    top = max(cell["high"] for model in MODELS for cell in rates[model].values())
    return (int(top * 10 - 1e-9) + 1) / 10


def panel(rates: dict, noise: str, colours: dict, top: float) -> str:
    """One noise: three strengths from left to right, one line per model, bars for the 95% interval."""
    def y(value: float) -> float:
        return TOP + (HEIGHT - TOP - BOTTOM) * (1 - value / top)

    xs = [LEFT + 34 + i * (WIDTH - LEFT - RIGHT - 68) / 2 for i in range(3)]
    parts = [f'<text x="{LEFT}" y="20" font-size="15" font-weight="600" fill="{colours["ink"]}">'
             f'{"Street noise" if noise == "street" else "Metro noise"}</text>']
    ticks = round(top * 10)
    step = 2 if ticks > 6 else 1
    for tick in range(0, ticks + 1, step):
        height = y(tick / 10)
        parts.append(f'<line x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{height:.1f}" y2="{height:.1f}" stroke="{colours["grid"]}"/>'
                     f'<text x="{LEFT - 8}" y="{height + 4:.1f}" font-size="12" text-anchor="end" fill="{colours["soft"]}">{tick * 10}%</text>')
    for x, label in zip(xs, STEPS.values()):
        parts.append(f'<text x="{x:.0f}" y="{HEIGHT - 12}" font-size="12" text-anchor="middle" fill="{colours["soft"]}">{label}</text>')
    names = ["quiet", f"{noise}_mild", f"{noise}_strong"]
    lines, dots = [], []
    for number, (model, title) in enumerate(MODELS.items()):
        shift = (number - 1) * 9
        points = [(x + shift, rates[model][c]) for x, c in zip(xs, names)]
        path = " ".join(f"{x:.1f},{y(c['cer']):.1f}" for x, c in points)
        lines.append(f'<polyline points="{path}" fill="none" stroke="{colours[model]}" stroke-width="2" stroke-linejoin="round"/>')
        for (x, cell), step_name in zip(points, STEPS.values()):
            text = f'{title}, {step_name}: {cell["cer"]:.1%} wrong (95% interval {cell["low"]:.1%} to {cell["high"]:.1%})'
            dots.append(f'<g class="mark" data-tip="{text}"><title>{text}</title>'
                        f'<rect x="{x - 5:.1f}" y="{TOP}" width="10" height="{HEIGHT - TOP - BOTTOM}" fill="transparent"/>'
                        f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y(cell["low"]):.1f}" y2="{y(cell["high"]):.1f}" stroke="{colours[model]}" stroke-width="1.5"/>'
                        f'<circle cx="{x:.1f}" cy="{y(cell["cer"]):.1f}" r="4.5" fill="{colours[model]}" stroke="{colours["surface"]}" stroke-width="2"/></g>')
    return "".join(parts + lines + dots)


def readme_svg(rates: dict) -> str:
    top, width = ceiling(rates), 2 * WIDTH + 20
    legend, x = [], 44
    for model, title in MODELS.items():
        legend.append(f'<circle cx="{x}" cy="{HEIGHT + 18}" r="5" fill="{FIXED[model]}"/>'
                      f'<text x="{x + 11}" y="{HEIGHT + 22}" font-size="13" fill="{FIXED["ink"]}">{title}</text>')
        x += 40 + 7 * len(title)
    note = (f'<text x="{x + 6}" y="{HEIGHT + 22}" font-size="12" fill="{FIXED["soft"]}">'
            "8-bit versions. Bars: 95% interval.</text>")
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {HEIGHT + 36}" width="{width}" height="{HEIGHT + 36}" '
            'font-family="system-ui, -apple-system, Segoe UI, sans-serif" role="img" '
            'aria-label="Share of wrong characters for three models without noise, with mild and with strong noise">'
            f'<rect width="100%" height="100%" fill="{FIXED["surface"]}"/>{panel(rates, "street", FIXED, top)}'
            f'<g transform="translate({WIDTH + 20} 0)">{panel(rates, "metro", FIXED, top)}</g>{"".join(legend)}{note}</svg>\n')


def page_svgs(rates: dict) -> str:
    top = ceiling(rates)
    return "".join(f'<svg viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-label="{noise} noise chart">'
                   f'{panel(rates, noise, PAGE, top)}</svg>' for noise in ("street", "metro"))
