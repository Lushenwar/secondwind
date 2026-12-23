"""The published numbers must be exactly what the saved runs say."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
import report


def test_readme_tables_and_charts_match_the_saved_runs():
    for path, text in report.build().items():
        assert path.read_text(encoding="utf-8") == text, f"{path.name} is out of date. Run: python bench/report.py"


def test_backup_wins_only_where_its_slowest_pause_beats_the_fastest_reread():
    def setup(pauses):
        return {"crashes": [{"length": length, "mode": mode, "pause_ms": pause}
                            for length, modes in pauses.items() for mode, values in modes.items() for pause in values]}

    clear, overlap = {"reread": [9, 8], "backup": [5, 7]}, {"reread": [9, 6], "backup": [5, 7]}
    assert report.wins_from(setup({60: clear, 250: overlap, 1000: clear, 4000: clear})) == 1000
    assert report.wins_from(setup({60: clear, 250: overlap})) is None
    assert report.wins_from(setup({60: clear, 250: clear})) == 60


def test_every_saved_benchmark_run_is_complete_and_says_what_it_ran_on():
    for path in report.RUNS.glob("*.json"):
        run = json.loads(path.read_text(encoding="utf-8"))
        if run["step"] == "benchmark":
            assert run["complete"] and run["exit_code"] == 0
            assert all(run[key] for key in ("model", "dtype", "device", "torch", "cuda", "driver", "python", "commit")), path.name
            assert "dirty" not in run["commit"]
