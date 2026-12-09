"""
Palette validator — Python port of the data-viz skill's `validate_palette.js`.

Ported because this project's toolchain has no Node runtime, and the rule is
that colourblind-safety is **computed, not eyeballed**. Thresholds, the OKLab
conversion and the Machado CVD matrices are carried over unchanged so results
match the reference implementation.

Usage
-----
    python scripts/validate_palette.py "#257de0,#f47230,..." --mode light
    python scripts/validate_palette.py "#..." --mode dark --pairs all
"""

from __future__ import annotations

import argparse
import math

BAND = {"light": (0.43, 0.78), "dark": (0.48, 0.70)}   # OKLCH L
CHROMA_FLOOR = 0.10
CVD_TARGET, CVD_FLOOR = 8.0, 6.0
NORMAL_FLOOR = 15.0
CONTRAST_MIN = 3.0
ORDINAL_MIN_DL = 0.06      # min OKLCH delta-L between adjacent ordinal steps
ORDINAL_LIGHT_FLOOR = 2.0  # lightest step must clear this contrast vs surface
DEFAULT_SURFACE = {"light": "#ffffff", "dark": "#191919"}

MACHADO = {
    "protan": [[0.152286, 1.052583, -0.204868],
               [0.114503, 0.786281, 0.099216],
               [-0.003882, -0.048116, 1.051998]],
    "deutan": [[0.367322, 0.860646, -0.227968],
               [0.280085, 0.672501, 0.047413],
               [-0.011820, 0.042940, 0.968881]],
    "tritan": [[1.255528, -0.076749, -0.178779],
               [-0.078411, 0.930809, 0.147602],
               [0.004733, 0.691367, 0.303900]],
}


def hex2srgb(h: str) -> list[float]:
    h = h.strip().lstrip("#")
    return [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]


def s2lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def lin(h: str) -> list[float]:
    return [s2lin(c) for c in hex2srgb(h)]


def rel_lum(h: str) -> float:
    r, g, b = lin(h)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    hi, lo = sorted((rel_lum(a), rel_lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def oklab_from_lin(rgb: list[float]) -> tuple[float, float, float]:
    r, g, b = rgb
    l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    return (
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    )


def oklch(h: str) -> tuple[float, float]:
    L, a, b = oklab_from_lin(lin(h))
    return L, math.hypot(a, b)


def simulate(h: str, kind: str) -> list[float]:
    r, g, b = lin(h)
    M = MACHADO[kind]
    return [min(1.0, max(0.0, M[i][0] * r + M[i][1] * g + M[i][2] * b)) for i in range(3)]


def delta_e(h1: str, h2: str, kind: str | None = None) -> float:
    a = oklab_from_lin(simulate(h1, kind) if kind else lin(h1))
    b = oklab_from_lin(simulate(h2, kind) if kind else lin(h2))
    return 100 * math.dist(a, b)


def validate(palette: list[str], mode: str = "light", surface: str | None = None,
             pairs: str = "adjacent") -> tuple[list[tuple], bool]:
    surface = surface or DEFAULT_SURFACE[mode]
    lo, hi = BAND[mode]
    report, ok = [], True

    offband = [(c, round(oklch(c)[0], 3)) for c in palette if not (lo <= oklch(c)[0] <= hi)]
    ok &= not offband
    report.append(("Lightness band", "pass" if not offband else "FAIL",
                   f"outside band: {offband}" if offband else f"all {len(palette)} inside L {lo}–{hi}"))

    lowc = [(c, round(oklch(c)[1], 3)) for c in palette if oklch(c)[1] < CHROMA_FLOOR]
    ok &= not lowc
    report.append(("Chroma floor", "pass" if not lowc else "FAIL",
                   f"reads gray: {lowc}" if lowc else f"all {len(palette)} >= {CHROMA_FLOOR}"))

    n = len(palette)
    pairlist = ([(i, j) for i in range(n) for j in range(i + 1, n)] if pairs == "all"
                else [(i, i + 1) for i in range(n - 1)])
    worst = min(((delta_e(palette[i], palette[j], k), k, palette[i], palette[j])
                 for k in ("protan", "deutan") for i, j in pairlist), default=(99, "", "", ""))
    tri = min((delta_e(palette[i], palette[j], "tritan") for i, j in pairlist), default=99)
    wd = worst[0]
    state = "pass" if wd >= CVD_TARGET else ("floor" if wd >= CVD_FLOOR else "FAIL")
    ok &= state != "FAIL"
    report.append(("CVD separation", state,
                   f"worst {pairs} {worst[3]}↔{worst[2]} ΔE {wd:.1f} ({worst[1]}) · tritan {tri:.1f}"))

    nworst = min(((delta_e(palette[i], palette[j]), palette[i], palette[j]) for i, j in pairlist),
                 default=(99, "", ""))
    nstate = "pass" if nworst[0] >= NORMAL_FLOOR else "FAIL"
    ok &= nstate != "FAIL"
    report.append(("Normal-vision floor", nstate,
                   f"worst {pairs} {nworst[2]}↔{nworst[1]} ΔE {nworst[0]:.1f} (normal)"))

    low = [(c, round(contrast(c, surface), 2)) for c in palette if contrast(c, surface) < CONTRAST_MIN]
    report.append(("Contrast vs surface", "relief" if low else "pass",
                   f"below {CONTRAST_MIN}:1 — needs visible labels or table view: {low}"
                   if low else f"all {len(palette)} >= {CONTRAST_MIN}:1"))
    return report, ok


def okhue(h: str) -> float:
    _, a, b = oklab_from_lin(lin(h))
    return (math.degrees(math.atan2(b, a)) % 360 + 360) % 360


def validate_ordinal(palette: list[str], mode: str = "light",
                     surface: str | None = None) -> tuple[list[tuple], bool]:
    """
    Ordered categories (risk bands, funnel stages, tiers) take a ONE-HUE ramp,
    not categorical hues. The categorical gates fail a correct ramp by design,
    so these checks verify it reads as a ramp instead: one hue, monotone
    lightness with visible gaps, and a pale end that still reads as a mark.
    """
    surface = surface or DEFAULT_SURFACE[mode]
    report, ok = [], True
    Ls = [oklch(c)[0] for c in palette]

    order = sorted(range(len(Ls)), key=lambda i: Ls[i])
    mono = order == list(range(len(Ls))) or order == list(range(len(Ls)))[::-1]
    ok &= mono
    report.append(("Lightness monotone", "pass" if mono else "FAIL",
                   "steps read light→dark" if mono
                   else f"out of order — L {[round(l, 3) for l in Ls]}"))

    gaps = [abs(Ls[i + 1] - Ls[i]) for i in range(len(Ls) - 1)]
    thin = [(palette[i], palette[i + 1], round(g, 3))
            for i, g in enumerate(gaps) if g < ORDINAL_MIN_DL]
    ok &= not thin
    report.append(("Adjacent ΔL", "pass" if not thin else "FAIL",
                   f"steps too close: {thin}" if thin else f"all gaps >= {ORDINAL_MIN_DL}"))

    by_l = sorted(palette, key=lambda c: oklch(c)[0])
    lightest = by_l[-1] if mode == "light" else by_l[0]
    cr = contrast(lightest, surface)
    ok &= cr >= ORDINAL_LIGHT_FLOOR
    report.append(("Light-end contrast", "pass" if cr >= ORDINAL_LIGHT_FLOOR else "FAIL",
                   f"{lightest} at {cr:.2f}:1 vs surface"))

    hues = [okhue(c) for c in palette]
    spread = max(hues) - min(hues)
    if spread > 180:
        spread = 360 - spread
    one_hue = spread <= 40
    ok &= one_hue
    report.append(("Single hue", "pass" if one_hue else "FAIL", f"hue spread {spread:.0f}°"))
    return report, ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("palette")
    ap.add_argument("--mode", default="light", choices=["light", "dark"])
    ap.add_argument("--surface")
    ap.add_argument("--pairs", default="adjacent", choices=["adjacent", "all"])
    ap.add_argument("--ordinal", action="store_true",
                    help="validate as a one-hue ordered ramp instead of categorical hues")
    a = ap.parse_args()
    cols = [c.strip() for c in a.palette.split(",") if c.strip()]
    report, ok = (validate_ordinal(cols, a.mode, a.surface) if a.ordinal
                  else validate(cols, a.mode, a.surface, a.pairs))
    surf = a.surface or DEFAULT_SURFACE[a.mode]
    kind = "ordinal ramp" if a.ordinal else f"categorical · pairs={a.pairs}"
    print(f"\n{len(cols)} colors · mode={a.mode} · surface={surf} · {kind}")
    print("─" * 92)
    for name, state, detail in report:
        mark = {"pass": "✓", "floor": "▲", "relief": "▲", "FAIL": "✗"}.get(state, "?")
        print(f" {mark} {name:<22} {state:<7} {detail}")
    print("─" * 92)
    print(" RESULT:", "PASS" if ok else "FAIL", "\n")


if __name__ == "__main__":
    main()
