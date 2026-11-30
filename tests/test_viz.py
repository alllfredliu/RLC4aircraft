"""In-process and CLI rendering verification for paper figures (Figs. 10-28)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from PIL import Image


def _load_make_figures():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("make_figures_mod", root / "scripts/make_figures.py")
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_figures_render(tmp_path):
    make_figures = _load_make_figures()
    out = tmp_path / "figures"
    written = make_figures.render("synthetic", out)
    numbers = [10, 12, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28]
    assert len(written) == len(numbers)
    assert sorted(p.name for p in out.iterdir()) == [f"fig{i:02d}.png" for i in numbers]
    for path in out.iterdir():
        assert path.stat().st_size > 5 * 1024
        with Image.open(path) as png:
            assert png.format == "PNG"
            png.verify()


def test_prey_chaser_figure_labels():
    from rlc4aircraft.viz import tracks

    make_figures = _load_make_figures()
    prey = make_figures.synthetic_run(2)
    chaser = make_figures.synthetic_run(2, alternate=True)
    fig27 = tracks.plot_fig27_prey_chaser_windows(prey, chaser)
    fig28 = tracks.plot_fig28_prey_chaser_map(prey, chaser)
    labels27 = [t.get_text() for t in fig27.axes[0].get_legend().get_texts()]
    labels28 = [t.get_text() for t in fig28.axes[0].get_legend().get_texts()]
    assert labels27[:2] == ["Prey", "Chaser"]
    assert labels28[:2] == ["Prey", "Chaser"]
    assert "Prey" in fig27.get_suptitle() and "Prey" in fig28.get_suptitle()
