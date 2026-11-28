import os
import subprocess
import sys
from pathlib import Path

from PIL import Image


def test_figures_render(tmp_path):
    root = Path(__file__).resolve().parents[1]
    out = tmp_path / "figures"
    subprocess.run(
        [sys.executable, str(root / "scripts/make_figures.py"), "--source", "synthetic", "--out", str(out)],
        check=True,
        cwd=root,
        env={**os.environ, "PYTHONPATH": str(root / "src"), "MPLCONFIGDIR": str(tmp_path / "mpl")},
    )
    numbers = [10, 12, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28]
    assert sorted(p.name for p in out.iterdir()) == [f"fig{i:02d}.png" for i in numbers]
    for path in out.iterdir():
        assert path.stat().st_size > 5 * 1024
        with Image.open(path) as png:
            assert png.format == "PNG"
            png.verify()
