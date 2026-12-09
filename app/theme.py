"""
Chart tokens for the ChurnTrack dashboard — pastel pink → burgundy.

Every colour is generated in OKLCH and checked with
``scripts/validate_palette.py`` against the white chart surface:

    risk bands (ordinal ramp)        PASS  monotone, ΔL ≥ 0.06, single hue 4°
    sequential ramp (4 steps)        PASS  light end 2.63:1
    two-series categorical           PASS  CVD ΔE 30.1, normal ΔE 31.1

A single hue family has a hard limit on categorical identity, and it is
measured, not guessed: **two series is the maximum.** Three same-hue steps
fail the normal-vision floor (ΔE 13.6 < 15) and four fail it badly (10.2).
That is why the model-comparison chart is drawn as **small multiples** — one
panel per metric, single colour — rather than four grouped series. Reach for
facets when the palette runs out, never for a fifth shade nobody can
distinguish.

Risk severity is ordered magnitude, so it takes the ordinal ramp: light pink
= Low, deep burgundy = Critical.
"""

from __future__ import annotations

from matplotlib.colors import LinearSegmentedColormap

# ---- surfaces & ink ----
SURFACE = "#ffffff"          # chart + card surface
PLANE = "#fdf4f7"            # page background (palest pink)
PLANE_ALT = "#f9e9ef"        # sidebar / secondary surface
INK = "#321017"              # primary text — 17.18:1 on white
INK_MUTED = "#7e6066"        # axis ticks, captions — 5.60:1
GRID = "#f2dfe6"             # hairline grid
AXIS = "#d9b9c6"             # baseline / axis rule
BORDER = "rgba(50,16,23,0.12)"

# ---- accents ----
ACCENT = "#ac2d56"           # primary burgundy — 6.43:1 on white
ACCENT_DEEP = "#7e0330"      # deepest burgundy
ACCENT_SOFT = "#e795b1"      # pastel pink
ACCENT_TINT = "#fdeaf1"      # wash for note boxes / highlights

# ---- single-measure bars (one colour, no legend) ----
SEQUENTIAL = ACCENT

# ---- sequential ramp (validated ordinal, lightest clears 2:1) ----
SEQ_RAMP = ["#e283a0", "#cf577b", "#ac2951", "#79042b"]

# ---- table cell wash (pandas Styler.background_gradient) ----
# Deliberately confined to the PALE half of the ramp: a cell wash sits under
# body text that always wears INK, so every step must clear 4.5:1 against it.
# ACCENT_SOFT, the darkest step here, reads 7.6:1 — the full SEQ_RAMP would not.
TABLE_CMAP = LinearSegmentedColormap.from_list(
    "churntrack_wash", [ACCENT_TINT, "#f7c9d8", ACCENT_SOFT]
)

# ---- categorical: TWO series maximum (see module docstring) ----
SERIES_2 = ["#992141", "#e795b1"]
MAX_CATEGORICAL_SERIES = 2

# ---- risk bands: ordinal ramp, light = low severity ----
RISK_RAMP = {
    "Low": "#e795b1",
    "Medium": "#d25e83",
    "High": "#ac2d56",
    "Critical": "#7e0330",
}
RISK_ORDER = ["Critical", "High", "Medium", "Low"]

# ---- status (reserved; always paired with an icon + label) ----
STATUS = {
    "good": "#0aac23",
    "warning": "#fbb315",
    "serious": "#f18a59",
    "critical": "#dc3c3d",
}

FONT = "ui-sans-serif, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"

# Plotly toolbar: shown ALWAYS, not just on hover, so the chart advertises that
# it can be zoomed, panned and downloaded. Hiding it is the single biggest
# reason users believe a chart is a static picture.
PLOTLY_CONFIG = {
    "displayModeBar": True,
    "displaylogo": False,
    "scrollZoom": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d", "toggleSpikelines"],
    "toImageButtonOptions": {"format": "png", "filename": "churntrack", "scale": 2},
}


def plotly_layout(**overrides) -> dict:
    """Recessive chrome, generous hover labels, always-on toolbar."""
    base = dict(
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family=FONT, size=13, color=INK),
        title=dict(text="", font=dict(size=15, color=INK)),
        margin=dict(l=8, r=8, t=52, b=8),
        xaxis=dict(
            gridcolor=GRID, linecolor=AXIS, zerolinecolor=GRID,
            tickfont=dict(color=INK_MUTED, size=12),
            title=dict(font=dict(color=INK_MUTED, size=12)),
        ),
        yaxis=dict(
            gridcolor=GRID, linecolor=AXIS, zerolinecolor=GRID,
            tickfont=dict(color=INK_MUTED, size=12),
            title=dict(font=dict(color=INK_MUTED, size=12)),
        ),
        legend=dict(
            font=dict(color=INK_MUTED, size=12),
            bgcolor="rgba(0,0,0,0)", orientation="h",
            yanchor="bottom", y=1.02, xanchor="left", x=0,
        ),
        hoverlabel=dict(
            font=dict(family=FONT, size=13, color="#ffffff"),
            bgcolor=ACCENT_DEEP, bordercolor=ACCENT_DEEP, align="left",
        ),
        hovermode="closest",
        # NOTE: do NOT set dragmode="pan" here — it swallows the click that
        # Streamlit needs to register a point selection on bar charts.
        dragmode=False,
        transition=dict(duration=250, easing="cubic-in-out"),
    )
    base.update(overrides)
    return base


def money(x: float, decimals: int = 0) -> str:
    """Compact currency for tiles: $1.6M / $412K / $8,230."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "—"
    sign = "-" if x < 0 else ""
    x = abs(x)
    if x >= 1_000_000:
        return f"{sign}${x / 1_000_000:,.{max(decimals, 2)}f}M"
    if x >= 10_000:
        return f"{sign}${x / 1_000:,.0f}K"
    return f"{sign}${x:,.{decimals}f}"
