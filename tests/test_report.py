"""The published numbers must be exactly what the saved runs say."""
import json
import sys
from pathlib import Path
from xml.etree import ElementTree

import pytest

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


def many_run(seed, lengths=(1000,), dtype="bfloat16", **changes):
    """A made-up run of bench/many_chats.py. With n chats, backup pauses are 100 + n ms and more, reread 10 times that."""
    def crash(chats, mode):
        scale = 10 if mode == "reread" else 1
        return {"chats": chats, "mode": mode, "recoveries": [
            {"chat": chat, "pause_ms": scale * (100 + chats + chat + seed), "detect_ms": 2, "recover_ms": 30, "first_ms": 40} for chat in range(chats)]}

    kinds = [(chats, mode) for chats in (1, 4, 16) for mode in report.MODES]
    return {"step": "many_chats", "exit_code": 0, "complete": True, "wrong": 0, "model": "Qwen2.5-0.5B", "dtype": dtype,
            "device": "NVIDIA L4", "devices": ["cuda", "cuda"], "lengths": list(lengths), "commit": "abc", "seed": seed,
            "crashes": [crash(*kind) for kind in kinds for _ in range(3)],
            "speeds": [{"chats": chats, "mode": mode, "tokens_per_s": 30 * chats, "tokens_per_s_with_prompts": 20 * chats} for chats, mode in kinds],
            "memory": [{"chats": chats, "mode": mode, "gpu_mb": 5000 + chats, "gpu_idle_mb": 2000, "backup_mb": 12.5 * chats} for chats, mode in kinds],
            "compared": {f"{what} {chats} {mode}": 3 * chats for what in ("batching", "recovery") for chats, mode in kinds},
            "changes": [{"kind": "recovery", "chats": 16, "mode": "reread", "chat": 3, "at": 5, "top2_gap": 0.125}], **changes}


def save_runs(folder, **runs):
    for name, run in runs.items():
        (folder / f"{name}.json").write_text(json.dumps(run))


def test_many_chat_runs_of_one_setup_are_merged(tmp_path):
    save_runs(tmp_path, a=many_run(1), b=many_run(2), mix=many_run(1, lengths=(250, 4000)),
              **{"smoke-x": many_run(9), "smoke-no": many_run(1, complete=False)}, other={"step": "benchmark"})
    many = report.load_many(tmp_path)
    assert {key[1]: setup["files"] for key, setup in many.items()} == {(1000,): ["a.json", "b.json"], (250, 4000): ["mix.json"]}
    setup = next(setup for key, setup in many.items() if key[1] == (1000,))
    assert len(report.of_kind(setup["crashes"], 16, "backup")) == 6
    # 4 chats, seeds 1 and 2: pauses 105..108 and 106..109. The slowest chats are 108 and 109.
    assert report.many_pauses(setup, 4, "backup") == (107, 108.5, 109)


def test_a_failed_many_chat_run_is_never_published(tmp_path):
    for bad in ({"wrong": 1}, {"exit_code": 1}):
        save_runs(tmp_path, a=many_run(1, **bad))
        with pytest.raises(SystemExit, match="did not pass"):
            report.load_many(tmp_path)


def test_many_chat_tables_chart_and_readme_part(tmp_path):
    save_runs(tmp_path, a=many_run(1), b=many_run(1, dtype="float32", changes=[]))
    many = report.load_many(tmp_path)
    table = report.many_table(next(iter(many.values())))
    assert "| 16 | backup | 3 | 124 | 132 (132) | 480 | 320 | 200 | 3016 |" in table
    assert "| 16 | reread | 3 | 1245 | 1320 (1320) | 480 | 320 | - | 3016 |" in table
    assert "| 16 | backup | 1,000 | 124 (117-132) | 2 | 30 | 40 | 124 (132) |" in report.stage_table(next(iter(many.values())), (1000,))
    changed = report.changed_table(many)
    assert "bf16, one L4, 1,000 tokens each | crash, against no crash | reread | 63 | 1 | 0.125 to 0.125 |" in changed
    assert "fp32, one L4, 1,000 tokens each | crash, against no crash | reread | 63 | 0 | - |" in changed
    block = report.many_block(many)
    assert "the median chat paused for 124 ms with the backup and 1245 ms with rereading" in block
    root = ElementTree.fromstring(report.many_chart(many))
    lines = [element for element in root.iter() if element.tag.endswith("polyline")]
    assert len(lines) == 2 * 2 * 2  # panels, modes, median and slowest
    text = report.replace_block("x\n<!-- many chats: written by bench/report.py -->\nold\n<!-- end of many chats -->\ny", "many chats", block)
    assert block in text and "old" not in text


def test_without_many_chat_runs_nothing_new_is_written():
    if not report.load_many():
        assert {path.name for path in report.build()} == {"summary.md", "main.svg", "sizes.svg", "gpus.svg", "README.md"}


def test_every_saved_kill_run_is_counted():
    saved = [json.loads(path.read_text()) for path in report.RUNS.glob("*.json") if not path.name.startswith("smoke")]
    kills = sum(run["sigkills"] for run in saved if run.get("step") == "gpu_kills")
    assert kills == sum(row[0] for many in (False, True) for row in report.random_kill_totals(many=many).values())
