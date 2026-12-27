"""Transactional frame replacement without models, weights, or training data."""
import os
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from studio.ops.frames import save_project_timeline


def save(root, color):
    return save_project_timeline(
        root, dict(project_id="demo", width=6, height=6, fps=24),
        [Image.new("RGB", (6, 6), color)], preserve_raw_if_new=False,
    )


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("failure", ["frames", "timeline.json"])
def test_failed_swap_preserves_previous_project(tmp_path, existing, failure):
    if existing:
        save(tmp_path, "navy")
    def snapshot():
        return {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    before = snapshot()
    replace = os.replace

    def fail_once(src, dst):
        if Path(dst).name == failure and "_old_" not in Path(src).name:
            raise OSError("simulated disk failure")
        return replace(src, dst)

    with patch("studio.ops.frames.os.replace", side_effect=fail_once):
        with pytest.raises(OSError, match="simulated disk failure"):
            save(tmp_path, "red")
    assert snapshot() == before
    assert not list(tmp_path.glob(".frames_*"))
    assert (tmp_path / "frames").exists() is existing
    save(tmp_path, "green")
    assert (tmp_path / "frames/frame_0001.png").is_file()
