"""Findings about the many-chat benchmark. Each test states what a reader of the numbers would expect."""
import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
import many_chats
import report
from secondwind import worker
from secondwind.router import Router
from test_report import many_run, save_runs
from tiny import make_tiny_model

SCALE = 10  # one simulated position stands for ten


def l4_model():
    """A tiny model whose passes last as long as those of the 0.5B model in bf16 on the L4 (smoke-many.json, l4-bf16-*.json)."""
    model = make_tiny_model(max_position_embeddings=512, vocab_size=256)

    def wait(module, args):
        rows, width = args[0].shape
        tokens = rows * width * SCALE
        each = 0.0275 if rows == 1 else 0.0325  # ms per prompt token, alone and in a group
        time.sleep((30 if width == 1 else max(31, tokens * each)) / 1000)

    model.model.embed_tokens.register_forward_pre_hook(wait)
    return model


def l4_serve(*args, pass_tokens=32768 // SCALE):
    worker.PASS_TOKENS = pass_tokens
    worker.warm_up = lambda model, spec: None
    worker.serve(*args)


def simulate(monkeypatch, lengths, chats, mode, target=l4_serve):
    """One crash trial of the benchmark. Return its row and the time of every token."""
    seen, write = [], many_chats.write

    def spy(*args):
        seen.append(write(*args))
        return seen[-1]

    monkeypatch.setattr(many_chats, "write", spy)
    prompts = [[token % 256 for token in many_chats.make_prompt(lengths[n % len(lengths)] // SCALE, n)] for n in range(chats)]
    with Router(l4_model, target=target) as router:
        _, row = many_chats.crash_trial(router, prompts, mode)
    return row, seen[0][1]


def silences(row, times):
    """For each chat: (first pause, longest silence from the crash on), in ms."""
    pairs = []
    for one, at in zip(row["recoveries"], times):
        gaps = [1000 * (b - a) for a, b in zip(at, at[1:])]
        crash = min(range(len(gaps)), key=lambda n: abs(gaps[n] - one["pause_ms"]))
        pairs.append((one["pause_ms"], max(gaps[crash:])))
    return pairs


def test_the_reported_pause_is_the_longest_silence_after_the_crash(monkeypatch):
    """Rereading gives a short chat one token, then the long prompts stop it again. Only the first gap is recorded."""
    row, times = simulate(monkeypatch, (250, 1000, 4000), 16, "reread")
    for number, (pause, longest) in enumerate(silences(row, times)):
        reported = row["recoveries"][number].get("longest_gap_ms", pause)
        assert longest < 1.3 * reported + 20, f"chat {number}: reported {reported:.0f} ms, silent for {longest:.0f} ms"


def test_a_run_that_was_aborted_by_a_lost_chat_is_not_dropped_silently(tmp_path):
    """crash_trial ends with SystemExit when a chat is lost, before `complete` is set. The good runs must not hide that."""
    aborted = many_run(2, exit_code=1)
    del aborted["complete"], aborted["wrong"]
    save_runs(tmp_path, a=many_run(1), b=aborted)
    with pytest.raises(SystemExit):
        report.load_many(tmp_path)


def test_a_run_cut_short_says_so(tmp_path):
    save_runs(tmp_path, a=many_run(1, trials_left=37))
    text = report.many_summary(report.load_many(tmp_path))
    assert "37" in text


def test_the_same_seed_twice_is_not_counted_as_new_repeats(tmp_path):
    save_runs(tmp_path, a=many_run(1), copy=many_run(1))
    with pytest.raises(SystemExit):
        report.load_many(tmp_path)


def test_a_mix_shows_that_short_chats_wait_longer_with_the_backup(tmp_path):
    """The numbers of smoke-many.json at 16 chats: 6 short chats pause 97 ms with rereading and 270 ms with the backup."""
    smoke = json.loads((report.RUNS / "smoke-many.json").read_text())
    save_runs(tmp_path, mix=smoke)
    text = report.many_block(report.load_many(tmp_path))
    assert " 97 " in text, "nothing in the README part says what the short chats of the mix paused for"


def test_kill_runs_with_many_chats_do_not_change_the_one_chat_headline(tmp_path):
    """The headline says 'changed 9 of 100 replies', but it divides changed replies by kills."""
    for path in report.RUNS.glob("*.json"):
        (tmp_path / path.name).write_text(path.read_text())
    before = report.random_kill_totals(tmp_path)[True, False]
    run = json.loads((report.RUNS / "kills-bf16-reread.json").read_text())
    run.update(chats=16, changed=150)
    (tmp_path / "kills-many-bf16-reread.json").write_text(json.dumps(run))
    assert report.random_kill_totals(tmp_path)[True, False] == before


def test_new_one_chat_runs_are_not_mixed_with_those_before_early_detection(tmp_path):
    for path in report.RUNS.glob("*.json"):
        (tmp_path / path.name).write_text(path.read_text())
    key = "0.5B", "bfloat16", "L4", 1
    before = len(report.load_runs(tmp_path)[key]["crashes"])
    run = json.loads((report.RUNS / "l4-bf16-1.json").read_text())
    run["commit"] = "bf8a31c00000"
    for row in run["crashes"]:
        row["pause_ms"] -= row["detect_ms"] - 1
        row["detect_ms"] = 1
    (tmp_path / "l4-bf16-new.json").write_text(json.dumps(run))
    try:
        setups = report.load_runs(tmp_path)
    except SystemExit:
        return
    assert len(setups[key]["crashes"]) in (before, len(run["crashes"])), "157 ms and 1 ms detection went into one median"
