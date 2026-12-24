"""Turn the saved GPU runs into tables and charts. Needs no GPU and no network.

    python bench/report.py

Reads results/gpu/*.json. Writes results/summary.md, the charts in results/, and the part of
README.md between the "headline" and "results" markers, so no number there is typed by hand.
Once there are runs of bench/many_chats.py, also results/many.svg, a section of the summary, and the
"many chats" part of README.md.
"""
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "gpu"
MODES = ("reread", "backup")
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


def load_runs(folder=RUNS):
    """Finished benchmark runs, smoke tests left out, merged by setup. Every repeat counts equally."""
    setups = defaultdict(lambda: {"crashes": [], "speeds": [], "parts": [], "files": [], "commits": set()})
    for path in sorted(folder.glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        if run.get("step") != "benchmark" or path.name.startswith("smoke") or not run.get("complete"):
            continue
        gpu = run["device"].replace("NVIDIA ", "").split("-")[0]
        gpus = len(set(run["devices"]))
        setup = setups[run["model"].removeprefix("Qwen2.5-"), run["dtype"], gpu, gpus]
        for key in ("crashes", "speeds", "parts"):
            setup[key] += run[key]
        setup["files"].append(path.name)
        setup["commits"].add(run["commit"])
        if len(setup["commits"]) > 1:
            raise SystemExit(f"{path.name} measured other code than the runs before it: {sorted(setup['commits'])}")
    return dict(setups)


def spread(values):
    return statistics.median(values), min(values), max(values)


def pauses(setup, length, mode, key="pause_ms"):
    return [row[key] for row in setup["crashes"] if (row["length"], row["mode"]) == (length, mode)]


def lengths(setup):
    return sorted({row["length"] for row in setup["crashes"]})


def wins_from(setup):
    """The first length from which every backup pause beats every reread pause, there and beyond."""
    first = None
    for length in reversed(lengths(setup)):
        if max(pauses(setup, length, "backup")) >= min(pauses(setup, length, "reread")):
            break
        first = length
    return first


def name(key, dtype=True):
    size, kind, gpu, gpus = key
    return f"{size}{', ' + {'float32': 'fp32', 'bfloat16': 'bf16'}[kind] if dtype else ''}, " + (
        f"one {gpu}" if gpus == 1 else f"two {gpu}s")


def order(key):
    size, kind, gpu, gpus = key
    return gpu != "L4", gpus, float(size[:-1]), kind == "bfloat16"


def full_table(key, setup):
    changed = sum(row["different_from"] is not None for row in setup["crashes"])
    lines = [f"### {name(key)}", "",
             f"{len(setup['files'])} runs ({', '.join(setup['files'])}), commit {', '.join(sorted(setup['commits']))}. "
             f"{len(setup['crashes'])} crashes, {changed} replies changed.", "",
             "| tokens | mode | n | pause ms, median (min-max) | detect | restore or reread | first new token | "
             "tokens/s | first token of a chat, ms | backup MB |", "|" + "---:|" * 10]
    for length in lengths(setup):
        megabytes = next(row["backup_mb"] for row in setup["parts"] if row["length"] == length)
        for mode in MODES:
            middle, low, high = spread(pauses(setup, length, mode))
            fast = [row for row in setup["speeds"] if (row["length"], row["mode"]) == (length, mode)]
            stage = [statistics.median(pauses(setup, length, mode, key)) for key in ("detect_ms", "recover_ms", "first_ms")]
            lines.append(
                f"| {length} | {mode} | {len(pauses(setup, length, mode))} | {middle:.0f} ({low:.0f}-{high:.0f}) | "
                f"{stage[0]:.0f} | {stage[1]:.0f} | {f'{stage[2]:.0f}' if mode == 'backup' else 'same pass'} | "
                f"{statistics.median(row['tokens_per_s'] for row in fast):.1f} | "
                f"{statistics.median(row['first_token_ms'] for row in fast):.0f} | "
                f"{f'{megabytes:.1f}' if mode == 'backup' else '-'} |")
    return "\n".join(lines) + "\n"


def main_table(setups):
    bf16, fp32 = (setups["0.5B", kind, "L4", 1] for kind in ("bfloat16", "float32"))
    lines = ["| tokens in the chat | bf16, reread | bf16, backup | fp32, reread | fp32, backup |", "|" + "---:|" * 5]
    for length in lengths(fp32):
        cells = []
        for setup in (bf16, fp32):
            middle = {mode: statistics.median(pauses(setup, length, mode)) for mode in MODES}
            for mode in MODES:
                cells.append(f"{middle[mode]:.0f}")
        lines.append(f"| {length:,} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def win_table(setups):
    lines = ["| model and GPU | backup clearly wins from | pause at 16,000 tokens: reread | backup | noticing the crash, in each pause |",
             "|---|---:|---:|---:|---:|"]
    for key in sorted(setups, key=order):
        setup, first = setups[key], wins_from(setups[key])
        last = [f"{statistics.median(pauses(setup, 16000, mode)):.0f} ms" for mode in MODES]
        lines.append(f"| {name(key)} | {f'{first:,} tokens' if first else 'never, up to 16,000'} | {last[0]} | {last[1]} | "
                     f"{statistics.median(row['detect_ms'] for row in setup['crashes']):.0f} ms |")
    return "\n".join(lines)


def chart(title, subtitle, panels):
    """Small multiples of pause against chat length: a line through the medians, bars from min to max."""
    width, height, left, top, gap = 330, 250, 58, 104, 34
    total = left + len(panels) * width + (len(panels) - 1) * gap + 20
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total} {top + height + 62}" role="img" '
           f'font-family="system-ui, -apple-system, Segoe UI, sans-serif">', f"<title>{title}</title>",
           '<rect width="100%" height="100%" rx="8" fill="#ffffff"/>',
           f'<text x="20" y="30" font-size="17" font-weight="600" fill="{INK}">{title}</text>',
           f'<text x="20" y="50" font-size="12.5" fill="{MUTED}">{subtitle}</text>']
    for index, (color, label) in enumerate(((ORANGE, "Reread the chat"), (BLUE, "Restore the KV backup"))):
        x = 20 + 150 * index
        out.append(f'<rect x="{x}" y="64" width="14" height="4" rx="2" fill="{color}"/>'
                   f'<text x="{x + 20}" y="71" font-size="12.5" fill="{INK}">{label}</text>')
    low, high = math.log(100), math.log(10000)

    def y_at(ms):
        return top + height * (1 - (math.log(ms) - low) / (high - low))

    x_low, x_high = math.log(50), math.log(20000)
    for number, (label, setup) in enumerate(panels):
        x0 = left + number * (width + gap)

        def x_at(length):
            return x0 + width * (math.log(length) - x_low) / (x_high - x_low)

        out.append(f'<text x="{x0}" y="{top - 9}" font-size="13" font-weight="600" fill="{INK}">{label}</text>')
        for ms, text in ((100, "0.1 s"), (200, "0.2"), (500, "0.5"), (1000, "1 s"), (2000, "2"), (5000, "5"), (10000, "10 s")):
            out.append(f'<line x1="{x0}" x2="{x0 + width}" y1="{y_at(ms):.1f}" y2="{y_at(ms):.1f}" stroke="{GRID}"/>')
            if number == 0:
                out.append(f'<text x="{x0 - 8}" y="{y_at(ms) + 4:.1f}" font-size="11.5" text-anchor="end" fill="{MUTED}">{text}</text>')
        for length, text in ((60, "60"), (250, "250"), (1000, "1K"), (4000, "4K"), (16000, "16K")):
            out.append(f'<text x="{x_at(length):.1f}" y="{top + height + 18}" font-size="11.5" text-anchor="middle" fill="{MUTED}">{text}</text>')
        for mode, color, shift in (("reread", ORANGE, -2), ("backup", BLUE, 2)):
            points = [(x_at(length) + shift, *map(y_at, spread(pauses(setup, length, mode)))) for length in lengths(setup)]
            for x, _, bottom, up in points:
                out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{bottom:.1f}" y2="{up:.1f}" stroke="{color}" stroke-width="2" stroke-opacity=".45"/>')
            path = " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in points)
            out.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
            for x, y, _, _ in points:
                out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}" stroke="#ffffff" stroke-width="2" paint-order="stroke"/>')
            x, y, _, _ = points[-1]
            value = statistics.median(pauses(setup, lengths(setup)[-1], mode)) / 1000
            out.append(f'<text x="{x:.1f}" y="{y + (22 if mode == 'backup' else -12):.1f}" font-size="12" font-weight="600" text-anchor="middle" fill="{INK}">{value:.2f} s</text>')
    out.append(f'<text x="{left}" y="{top + height + 44}" font-size="12" fill="{MUTED}">Tokens in the chat when the worker is '
               f'killed (log scale). Dots are medians, bars run from the fastest to the slowest crash.</text></svg>')
    return "\n".join(out) + "\n"


def random_kill_totals(folder=RUNS, many=False):
    """{(is bf16, has backup): [kills, replies changed, logit gaps where they changed, replies]}, for one chat or for many."""
    totals = defaultdict(lambda: [0, 0, [], 0])
    for path in sorted(folder.glob("kills*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        if run["exit_code"] or not run["complete"] or run["wrong"] or run["other_exits"]:
            raise SystemExit(f"{path.name} did not pass")
        if (run.get("chats", 1) > 1) != many:
            continue
        row = totals[run["dtype"] == "bfloat16", run["mode"] == "backup"]
        row[0] += run["sigkills"]
        row[1] += run["changed"]
        row[2] += [reply["top2_gap"] for reply in run["replies"] if reply["changed_at"] is not None]
        row[3] += len(run["replies"])
    return totals


def kill_table(folder=RUNS, many=False):
    lines = ["| dtype | recovery | SIGKILLs | replies | replies changed | gap between the two best logits there |", "|---|---|---:|---:|---:|---:|"]
    for (bf16, backup), (kills, changed, gaps, replies) in sorted(random_kill_totals(folder, many).items()):
        lines.append(f"| {'bf16' if bf16 else 'fp32'} | {'backup' if backup else 'reread'} | {kills} | {replies} | {changed} | "
                     f"{f'{min(gaps):.3g} to {max(gaps):.3g}' if gaps else '-'} |")
    return "\n".join(lines)


def load_many(folder=RUNS):
    """Finished many-chat runs, merged by setup and by the lengths of their chats. Seeds only add repeats."""
    setups = defaultdict(lambda: {"crashes": [], "speeds": [], "memory": [], "changes": [], "compared": defaultdict(int),
                                  "files": [], "commits": set(), "seeds": [], "containers": set(), "trials_left": 0})
    for path in sorted(folder.glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        if run.get("step") != "many_chats" or path.name.startswith("smoke"):
            continue
        if run["exit_code"] or not run.get("complete") or run["wrong"]:
            raise SystemExit(f"{path.name} did not pass")
        gpu = run["device"].replace("NVIDIA ", "").split("-")[0]
        key = run["model"].removeprefix("Qwen2.5-"), run["dtype"], gpu, len(set(run["devices"]))
        setup = setups[key, tuple(run["lengths"])]
        for part in ("crashes", "speeds", "memory", "changes"):
            setup[part] += run[part]
        for kind, count in run["compared"].items():
            setup["compared"][kind] += count
        setup["files"].append(path.name)
        setup["commits"].add(run["commit"])
        setup["containers"].add(run.get("container") or path.name)
        setup["trials_left"] += run.get("trials_left", 0)
        if run["seed"] in setup["seeds"]:
            raise SystemExit(f"{path.name} repeats seed {run['seed']}, so its chats are not new ones")
        setup["seeds"].append(run["seed"])
    return dict(setups)


def many_order(key):
    return order(key[0]), key[1]


def of_kind(rows, chats, mode):
    return [row for row in rows if (row["chats"], row["mode"]) == (chats, mode)]


def chat_counts(setup):
    return sorted({row["chats"] for row in setup["crashes"]})


def silence(one):
    """The longest a chat was silent from the crash on. A chat that goes on early can be stopped again by the others."""
    return one.get("longest_gap_ms", one["pause_ms"])


def many_pauses(setup, chats, mode):
    """Longest silence: the median over all chats and crashes, the median of each crash's worst chat, and the worst one seen."""
    crashes = of_kind(setup["crashes"], chats, mode)
    slowest = [max(map(silence, crash["recoveries"])) for crash in crashes]
    return (statistics.median(silence(one) for crash in crashes for one in crash["recoveries"]),
            statistics.median(slowest), max(slowest))


def many_speed(setup, chats, mode, key="tokens_per_s"):
    return statistics.median(row[key] for row in of_kind(setup["speeds"], chats, mode) if row.get(key))


def many_name(key):
    lengths = [f"{length:,}" for length in key[1]]
    tokens = f"{lengths[0]} tokens each" if len(lengths) == 1 else f"{', '.join(lengths[:-1])} and {lengths[-1]} tokens mixed"
    return f"{name(key[0])}, {tokens}"


def many_table(setup):
    lines = ["| chats | mode | crashes | longest silence ms: median chat | worst chat of a crash, median (highest) | "
             "tokens/s, all chats | the same, prompts included | backup MB | GPU MB added |", "|---:|---|" + "---:|" * 7]
    for chats in chat_counts(setup):
        for mode in MODES:
            crashes = of_kind(setup["crashes"], chats, mode)
            if not crashes:
                continue
            middle, slowest, worst = many_pauses(setup, chats, mode)
            memory = of_kind(setup["memory"], chats, mode)
            gpu = [row["gpu_mb"] - row["gpu_idle_mb"] for row in memory if row["gpu_mb"] is not None]
            lines.append(f"| {chats} | {mode} | {len(crashes)} | {middle:.0f} | {slowest:.0f} ({worst:.0f}) | "
                         f"{many_speed(setup, chats, mode):.0f} | {many_speed(setup, chats, mode, 'tokens_per_s_with_prompts'):.0f} | "
                         f"{f'{max(row['backup_mb'] for row in memory):.0f}' if mode == 'backup' and memory else '-'} | "
                         f"{max(gpu) if gpu else '-'} |")
    return "\n".join(lines)


def stage_table(setup, lengths):
    """What each pause is made of, for chats of each length. In a mix, a median over all chats would hide opposite results."""
    lines = ["| chats | mode | prompt tokens | first new token after ms, median (min-max) | detect | ready to read or write | "
             "first new token | longest silence, median (max) |", "|---:|---|" + "---:|" * 6]
    for chats in chat_counts(setup):
        for mode in MODES:
            for n, length in enumerate(lengths):
                rows = [one for crash in of_kind(setup["crashes"], chats, mode) for one in crash["recoveries"] if one["chat"] % len(lengths) == n]
                if not rows:
                    continue
                middle, low, high = spread([one["pause_ms"] for one in rows])
                stage = [statistics.median(one[key] for one in rows) for key in ("detect_ms", "recover_ms", "first_ms")]
                silent = [silence(one) for one in rows]
                lines.append(f"| {chats} | {mode} | {length:,} | {middle:.0f} ({low:.0f}-{high:.0f}) | {stage[0]:.0f} | {stage[1]:.0f} | "
                             f"{stage[2]:.0f} | {statistics.median(silent):.0f} ({max(silent):.0f}) |")
    return "\n".join(lines)


def changed_table(many):
    """What changed a reply: being written together with others, or the crash."""
    kinds = (("batching", "written with others, against alone"), ("repeat", "written with others twice, no crash"),
             ("recovery", "crash, against no crash"))
    lines = ["| run | compared | mode | replies | changed | gap between the two best logits there |", "|---|---|---|---:|---:|---:|"]
    for key in sorted(many, key=many_order):
        for kind, text in kinds:
            for mode in MODES:
                total = sum(count for label, count in many[key]["compared"].items()
                            if label.split()[0] == kind and label.split()[2] == mode)
                gaps = [row["top2_gap"] for row in many[key]["changes"] if (row["kind"], row["mode"]) == (kind, mode)]
                if total:
                    lines.append(f"| {many_name(key)} | {text} | {mode} | {total} | {len(gaps)} | "
                                 f"{f'{min(gaps):.3g} to {max(gaps):.3g}' if gaps else '-'} |")
    return "\n".join(lines)


def many_summary(many):
    parts = ["## Many chats at once\n\nAll chats are being written when their worker is killed, just after a token of the last "
             "chat to get its eighth.\nThe longest silence of a chat is the longest time without a token from its last one before the "
             "crash to its end.\nStages are medians over all chats, in ms. \"Ready\" means that the backup is loaded, or that a chat "
             "without one has its room. The first new token includes waiting for other chats.\nChats of one crash are not independent "
             "samples, so the number of crashes is what counts.\n"]
    for key in sorted(many, key=many_order):
        setup = many[key]
        parts.append(f"### {many_name(key)}\n\n{len(setup['files'])} runs ({', '.join(setup['files'])}), commit "
                     f"{', '.join(sorted(setup['commits']))}, in {len(setup['containers'])} containers. {setup['trials_left']} planned "
                     f"trials did not fit in the time.\n\n{many_table(setup)}\n\n{stage_table(setup, key[1])}\n")
    return "\n".join(parts) + "\n### Changed replies\n\n" + changed_table(many) + "\n"


def many_chart(many):
    """Pause against the number of chats: solid through the median chat, dashed through the slowest chat of a crash."""
    keys = sorted((key for key in many if len(chat_counts(many[key])) > 1), key=many_order)  # One count makes no line.
    width, height, left, top, gap = 330, 250, 58, 126, 34
    total = max(left + len(keys) * width + (len(keys) - 1) * gap + 20, 640)
    title = "Pause after a crash, with many chats on one worker"
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total} {top + height + 62}" role="img" '
           f'font-family="system-ui, -apple-system, Segoe UI, sans-serif">', f"<title>{title}</title>",
           '<rect width="100%" height="100%" rx="8" fill="#ffffff"/>',
           f'<text x="20" y="30" font-size="17" font-weight="600" fill="{INK}">{title}</text>',
           f'<text x="20" y="50" font-size="12.5" fill="{MUTED}">All chats are being written when the worker is killed. '
           'Longest time a chat then gets no token.</text>']
    for index, (color, label) in enumerate(((ORANGE, "Reread the chats"), (BLUE, "Restore the KV backups"))):
        x = 20 + 160 * index
        out.append(f'<rect x="{x}" y="64" width="14" height="4" rx="2" fill="{color}"/>'
                   f'<text x="{x + 20}" y="71" font-size="12.5" fill="{INK}">{label}</text>')
    for index, (dash, label) in enumerate((("", "median chat"), (' stroke-dasharray="5 4"', "slowest chat of a crash"))):
        x = 350 + 110 * index
        out.append(f'<line x1="{x}" x2="{x + 16}" y1="66" y2="66" stroke="{INK}" stroke-width="2"{dash}/>'
                   f'<text x="{x + 22}" y="71" font-size="12.5" fill="{INK}">{label}</text>')
    highest = max(many_pauses(setup, chats, mode)[1] for setup in (many[key] for key in keys) for chats in chat_counts(setup) for mode in MODES)
    step = next(size for size in (50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000) if highest / size <= 6)
    top_ms = step * math.ceil(highest / step)
    for number, key in enumerate(keys):
        setup, x0 = many[key], left + number * (width + gap)
        counts = chat_counts(setup)

        def x_at(chats):
            return x0 + width * (0.06 + 0.88 * (counts.index(chats) / max(1, len(counts) - 1)))

        def y_at(ms):
            return top + height * (1 - ms / top_ms)

        out.append(f'<text x="{x0}" y="{top - 25}" font-size="13" font-weight="600" fill="{INK}">{name(key[0])}</text>'
                   f'<text x="{x0}" y="{top - 9}" font-size="11.5" fill="{MUTED}">{many_name(key).removeprefix(name(key[0]) + ", ")}</text>')
        for ms in range(0, top_ms + 1, step):
            out.append(f'<line x1="{x0}" x2="{x0 + width}" y1="{y_at(ms):.1f}" y2="{y_at(ms):.1f}" stroke="{GRID}"/>')
            if number == 0:
                text = f"{ms / 1000:g} s" if step >= 500 else f"{ms} ms" if ms == top_ms else str(ms)
                out.append(f'<text x="{x0 - 8}" y="{y_at(ms) + 4:.1f}" font-size="11.5" text-anchor="end" fill="{MUTED}">{text}</text>')
        for chats in counts:
            out.append(f'<text x="{x_at(chats):.1f}" y="{top + height + 18}" font-size="11.5" text-anchor="middle" fill="{MUTED}">{chats}</text>')
        for mode, color in (("reread", ORANGE), ("backup", BLUE)):
            values = [many_pauses(setup, chats, mode) for chats in counts]
            for which, extra in ((1, ' stroke-dasharray="5 4"'), (0, "")):
                path = " ".join(f"{x_at(chats):.1f},{y_at(value[which]):.1f}" for chats, value in zip(counts, values))
                out.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"{extra}/>')
            for chats, value in zip(counts, values):
                out.append(f'<circle cx="{x_at(chats):.1f}" cy="{y_at(value[0]):.1f}" r="4" fill="{color}" stroke="#ffffff" stroke-width="2" paint-order="stroke"/>')
    out.append(f'<text x="{left}" y="{top + height + 44}" font-size="12" fill="{MUTED}">Chats on the worker when it is killed. '
               'Medians over all crashes.</text></svg>')
    return "\n".join(out) + "\n"


def pause_grid(many):
    """The worst chat of a crash, for every setup with more than one number of chats."""
    keys = sorted((key for key in many if len(chat_counts(many[key])) > 1), key=lambda key: (key[1], order(key[0])))
    kind = {"float32": "fp32", "bfloat16": "bf16"}
    lines = ["| tokens in each chat | chats | " + " | ".join(f"{kind[dtype]}, {mode}" for dtype in ("bfloat16", "float32") for mode in MODES) + " |",
             "|---:|---:|" + "---:|" * 4]
    for lengths_of in sorted({key[1] for key in keys}):
        setups = {key[0][1]: many[key] for key in keys if key[1] == lengths_of}
        for chats in sorted({chats for setup in setups.values() for chats in chat_counts(setup)}):
            cells = []
            for dtype in ("bfloat16", "float32"):
                for mode in MODES:
                    known = dtype in setups and of_kind(setups[dtype]["crashes"], chats, mode)
                    cells.append("{1:.0f} ({2:.0f})".format(*many_pauses(setups[dtype], chats, mode)) if known else "-")
            lines.append(f"| {' / '.join(f'{length:,}' for length in lengths_of)} | {chats} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def changed_totals(many):
    """Replies changed, over all lengths and numbers of chats: {(dtype, kind, mode): [replies, changed]}"""
    totals = defaultdict(lambda: [0, 0])
    for key, setup in many.items():
        for label, count in setup["compared"].items():
            kind, _, mode = label.split()
            totals[key[0][1], kind, mode][0] += count
        for row in setup["changes"]:
            totals[key[0][1], row["kind"], row["mode"]][1] += 1
    return totals


def changed_grid(many):
    totals = changed_totals(many)
    lines = ["| replies that changed | bf16, reread | bf16, backup | fp32, reread | fp32, backup |", "|---|" + "---:|" * 4]
    for kind, text in (("batching", "written with other chats, against alone"), ("repeat", "written with the same chats again, no crash"),
                       ("recovery", "after a crash, against no crash")):
        cells = [totals[dtype, kind, mode] for dtype in ("bfloat16", "float32") for mode in MODES]
        lines.append(f"| {text} | " + " | ".join(f"{changed} of {count}" if count else "-" for count, changed in cells) + " |")
    return "\n".join(lines)


def many_block(many, folder=RUNS):
    """For README.md. Every sentence states a number, so it stays true whatever the runs say."""
    lines = ["![Longest silence after a crash against the number of chats](results/many.svg)", "",
             "All chats are being written when their worker is killed. The pause here is the longest time a chat gets no token from then "
             "on. The table shows the worst chat of a crash in milliseconds: the median over the crashes, and the highest in brackets.", "",
             pause_grid(many), ""]
    for key in sorted(many, key=many_order):
        setup = many[key]
        least, most = chat_counts(setup)[0], chat_counts(setup)[-1]
        pause = {mode: many_pauses(setup, most, mode) for mode in MODES}
        alone, together = many_speed(setup, least, "backup"), many_speed(setup, most, "backup")
        loss = 100 * (1 - together / many_speed(setup, most, "reread"))
        memory = max(row["backup_mb"] for row in of_kind(setup["memory"], most, "backup"))
        repeats = sorted({len(of_kind(setup["crashes"], chats, mode)) for chats in chat_counts(setup) for mode in MODES})
        text = (f"- **{many_name(key)}** ({' to '.join(map(str, repeats))} crashes per number): with {most} chats, the median chat paused for "
                f"{pause['backup'][0]:.0f} ms with the backup and {pause['reread'][0]:.0f} ms with rereading. While writing, {most} chats "
                f"together get {together:.0f} tokens per second with the backup")
        if most > least:
            text += f", against {alone:.0f} for {'one chat' if least == 1 else f'{least} chats'}"
        text += f". That is {abs(loss):.1f}% {'less' if loss >= 0 else 'more'} than without the backup. The backups take {memory:.0f} MB."
        if setup["trials_left"]:
            text += f" {setup['trials_left']} planned trials did not fit in the time."
        lines.append(text)
    for key in sorted(many, key=many_order):
        if len(key[1]) > 1:
            lines += ["", f"**By chat length**, {many_name(key)}. Short chats go first, but with rereading they are stopped again while the "
                      "long ones are read:", "", stage_table(many[key], key[1])]
    lines += ["", "**What changed a reply**, in its first 40 tokens. No reply lost or repeated a token. In bf16, the result depends on which "
              "prompts are read in one pass, so even without a crash two runs can differ:", "", changed_grid(many)]
    if random_kill_totals(folder, many=True):
        lines += ["", "**Random kills** with up to 16 chats at once, against each chat alone. Writing chats together changes bf16 replies too, so "
                  "not every change here comes from the kill:", "", kill_table(folder, many=True)]
    return "\n".join(lines)


def many_headline(many):
    """The fullest worker with the longest chats, in bf16."""
    keys = [key for key in many if key[0][1] == "bfloat16" and len(key[1]) == 1]
    if not keys:
        return []
    key = max(keys, key=lambda key: key[1])
    chats = chat_counts(many[key])[-1]
    pause = {mode: many_pauses(many[key], chats, mode)[1] for mode in MODES}
    return [f"**With {chats} chats of {key[1][0]:,} tokens in bf16 on an NVIDIA L4, a crash pauses the worst chat for {pause['backup']:.0f} ms "
            f"instead of {pause['reread']:.0f} ms.** All {chats} go on with the other worker.", ""]


def headline_block(setups, many=()):
    """The bf16 result, because that is how the model is stored and normally run."""
    setup, length = setups["0.5B", "bfloat16", "L4", 1], 16000
    pause = {mode: statistics.median(pauses(setup, length, mode)) for mode in MODES}
    totals = random_kill_totals()
    kills, changed, *_ = totals[True, False]
    safe_kills, safe_changed, *_ = totals[True, True]
    speed = statistics.median(row["tokens_per_s"] for row in setup["speeds"])
    short = [size for size in lengths(setup) if size < wins_from(setup)]
    return "\n".join([
        *many_headline(many),
        f"**With one {length:,}-token chat, it is {pause['backup']:.0f} ms instead of "
        f"{pause['reread']:.0f} ms.** Without a backup, the next worker has to reread the whole chat. With "
        "one, it loads the model's KV cache, its memory of the chat, and goes on.", "",
        f"**The backup also keeps the reply the same.** After random kills of one chat in bf16, rereading changed {changed} of {kills} replies. "
        f"The backup changed {safe_changed} of {safe_kills}. bf16 numbers are coarse, and rereading does the same sums in one big batch "
        "instead of token by token, so the last digits round differently. When two next tokens are almost tied, that can pick the other "
        "one, and the rest of the reply follows it. The backup puts back the exact bytes, so nothing is rounded again. With many chats, being written together changes the rounding too, "
        "crash or no crash.", "",
        "**What it does not do:**", "",
        f"- It does not clearly help one short chat, up to {short[-1]:,} tokens in bf16.",
        f"- It is not a fast server. One chat gets only about {speed:.0f} tokens per second on the L4."])


def readme_block(setups):
    main = [setups["0.5B", kind, "L4", 1] for kind in ("float32", "bfloat16")]
    repeats = len(pauses(main[0], 1000, "backup"))
    slowdown = [100 * (1 - statistics.median(row["tokens_per_s"] for row in setup["speeds"] if (row["length"], row["mode"]) == (length, "backup"))
                       / statistics.median(row["tokens_per_s"] for row in setup["speeds"] if (row["length"], row["mode"]) == (length, "reread")))
                for setup in main for length in lengths(setup)]
    delays = [statistics.median(row["first_token_ms"] for row in setup["speeds"] if (row["length"], row["mode"]) == (16000, "backup"))
              - statistics.median(row["first_token_ms"] for row in setup["speeds"] if (row["length"], row["mode"]) == (16000, "reread"))
              for setup in main]
    megabytes = [next(row["backup_mb"] for row in setup["parts"] if row["length"] == 16000) for setup in main]
    detect = statistics.median(row["detect_ms"] for setup in main for row in setup["crashes"])
    crashes = [row for setup in setups.values() for row in setup["crashes"]]
    changed = [row for row in crashes if row["different_from"] is not None]
    by_mode = {mode: (sum(row["mode"] == mode for row in changed), sum(row["mode"] == mode for row in crashes)) for mode in MODES}
    gaps = f" There the two best tokens were at most {max(row['top2_gap'] for row in changed):.3g} logits apart." if changed else ""
    return "\n".join([
        "![Pause after a crash against chat length](results/main.svg)", "",
        f"Median pause in milliseconds with one chat, Qwen2.5-0.5B on one NVIDIA L4, {repeats} crashes per number. bf16 is how the model is "
        "stored and normally run. fp32 is slower and more exact:", "",
        main_table(setups), "",
        f"- **Finding the dead worker** takes about {detect:.0f} ms of every pause, with or without a backup.",
        f"- **Speed:** with the backup on, the median tokens per second were {statistics.median(slowdown):.1f}% lower in the middle case ({min(slowdown):.1f}% to {max(slowdown):.1f}% across lengths).",
        f"- **First token:** at 16,000 tokens it comes {delays[0]:.0f} ms later in fp32 and {delays[1]:.0f} ms later in bf16, because the prompt is saved first.",
        f"- **Memory:** a 16,000-token backup takes {megabytes[0]:.0f} MB in fp32 and {megabytes[1]:.0f} MB in bf16.",
        f"- **Same reply:** after these crashes, {by_mode['backup'][0]} of {by_mode['backup'][1]} replies changed with the backup "
        f"and {by_mode['reread'][0]} of {by_mode['reread'][1]} with rereading.{gaps}", "",
        "### Random kills", "",
        "Workers with one chat were killed with SIGKILL at random moments, half-sent messages and half-made copies included. A reply counts as "
        "changed if any token differs from the uninterrupted one. No reply lost or repeated a token.", "", kill_table(), "",
        "### Where the backup wins", "",
        "\"Clearly wins\" means that at this length and every longer one, the slowest backup pause beat the fastest reread. "
        "Rows where noticing the crash took over 100 ms were measured before the workers held a lock that tells the router at once:", "",
        win_table(setups), "",
        "![Larger models](results/sizes.svg)", "", "![Other GPU setups](results/gpus.svg)"])


def replace_block(text, label, block):
    start, end = f"<!-- {label}: written by bench/report.py -->", f"<!-- end of {label} -->"
    before, rest = text.split(start)
    return f"{before}{start}\n{block}\n{end}{rest.split(end)[1]}"


def build(folder=RUNS):
    """Return every generated file as {path: text}, README included."""
    setups, many = load_runs(folder), load_many(folder)
    small, results = ("0.5B", "bfloat16", "L4", 1), ROOT / "results"
    tables = "\n".join(full_table(key, setups[key]) for key in sorted(setups, key=order))
    files = {
        results / "summary.md": "# GPU results\n\nWritten by `python bench/report.py` from the files in `gpu/`. "
                                "All stages are medians, in ms.\nIn reread mode one forward pass both rereads the chat and "
                                "gives the next token, so it cannot be split.\n\n" + win_table(setups) + "\n\n" + tables,
        results / "main.svg": chart("The longer the chat, the more a KV backup saves", "Pause the user sees when a worker is killed. Qwen2.5-0.5B, both workers on one L4.",
                                    [("bf16", setups[small]), ("fp32", setups["0.5B", "float32", "L4", 1])]),
        results / "sizes.svg": chart("Larger models", "Pause after a crash on one L4, bf16.",
                                     [(f"Qwen2.5-{size}", setups[size, "bfloat16", "L4", 1]) for size in ("0.5B", "1.5B", "3B")]),
        results / "gpus.svg": chart("Other GPU setups", "Pause after a crash, Qwen2.5-0.5B, bf16.",
                                    [("One L4, shared by both workers", setups[small]), ("Two L4s, one worker each", setups["0.5B", "bfloat16", "L4", 2]),
                                     ("One A100", setups["0.5B", "bfloat16", "A100", 1])]),
        ROOT / "README.md": replace_block(replace_block((ROOT / "README.md").read_text(encoding="utf-8"), "headline",
                                                        headline_block(setups, many)), "results", readme_block(setups)),
    }
    if many:
        files[results / "summary.md"] += "\n" + many_summary(many)
        files[results / "many.svg"] = many_chart(many)
        if "<!-- many chats: written by bench/report.py -->" not in files[ROOT / "README.md"]:
            raise SystemExit("There are many-chat runs, so README.md needs these two lines where their results belong:\n"
                             "<!-- many chats: written by bench/report.py -->\n<!-- end of many chats -->")
        files[ROOT / "README.md"] = replace_block(files[ROOT / "README.md"], "many chats", many_block(many, folder))
    return files


if __name__ == "__main__":
    for path, text in build().items():
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)}")
