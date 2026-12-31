"""The website must not show folders from the computer the code ran on."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))

from run_summary import summarize_run


def test_paths_are_hidden():
    printed = f"Saved to {Path.home()}/tmp/r2t_sandbox_ab12/checkpoints/best.pth\nLog in {Path.home()}/logs"
    result = {"stages": {"validation": {"data": {"execution": {"success": True, "stdout": printed}}}}}
    assert summarize_run(result, [])["test"]["output"] == "Saved to checkpoints/best.pth\nLog in ~/logs"
