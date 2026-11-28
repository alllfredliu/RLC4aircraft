"""Shared presentation settings for headless, self-contained Matplotlib figures."""

from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

BLUE, ORANGE, GREEN = "#205a87", "#bd632e", "#29776c"


def canvas(title, rows=1, cols=1, *, sharex=False, size=None):
    with rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#d9e0e7",
            "grid.linewidth": 0.6,
            "lines.linewidth": 1.3,
        }
    ):
        fig = Figure(figsize=size or (4.6 * cols + 1.2, rows * 2.25 + 0.65), layout="constrained")
        FigureCanvasAgg(fig)
        axes = fig.subplots(rows, cols, squeeze=False, sharex=sharex)
        fig.suptitle(title, x=0.02, ha="left", weight="bold", color="#213346")
    return fig, axes.ravel()
