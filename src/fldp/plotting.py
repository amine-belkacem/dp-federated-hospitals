"""One colour convention for every figure of the project.

Series take the colours in this order; blue and orange only come last, once
everything else is used (the opposite of matplotlib's default cycle). Grey is
kept for references (centralized training, baselines). Three of these colours
are low-contrast on white, so every figure keeps a legend or direct labels.
"""

import matplotlib.pyplot as plt

TEAL = "#1baf7a"
VIOLET = "#6250d6"
MAGENTA = "#e87ba4"
YELLOW = "#eda100"
GREEN = "#008300"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
GREY = "#8a8986"

SERIES = [TEAL, VIOLET, MAGENTA, YELLOW, GREEN, BLUE, ORANGE]
REFERENCE = GREY
# 8 BloodMNIST classes: every colour is needed, grey included.
CLASS_COLORS = [TEAL, VIOLET, MAGENTA, YELLOW, GREEN, BLUE, ORANGE, GREY]


def style() -> None:
    plt.rcParams.update({
        "axes.prop_cycle": plt.cycler(color=SERIES),
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "font.size": 10,
    })
