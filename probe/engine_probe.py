"""The failing chat without any worker process or kill: alone, resumed, and batched in many ways."""
import os
import sys

import torch

from chats import BEGINNING, submitted
from resume_check import run
from secondwind.cpu import configure_cpu
from secondwind.engine import Engine
from tiny import make_varied_model

configure_cpu()
QUICK = "quick" in sys.argv
if sys.argv[1:] and sys.argv[1] != "quick":
    torch.set_num_threads(int(sys.argv[1]))
settings = " ".join(f"{name}={os.environ[name]}" for name in
                    ("ATEN_CPU_CAPABILITY", "MKL_ENABLE_INSTRUCTIONS", "MKL_CBWR") if name in os.environ) or "native"
print(f"== {settings} threads={torch.get_num_threads()} capability={torch.backends.cpu.get_cpu_capability()}")

model = make_varied_model()
chats = submitted(0)
prompt, limit = chats[2]
assert (len(prompt), limit) == (13, 53)


def show(name, row):
    top = row.topk(2)
    print(f"{name:34} top2={top.indices.tolist()} 49={row[49].item()!r} 152={row[152].item()!r} "
          f"gap49-152={(row[49] - row[152]).item():+.4e}")


tokens, rows = run(model, prompt, limit)
print("reference begins as in the failing runs:", tokens[:17] == BEGINNING, "then", tokens[17])
show("alone, generate()", rows[17])


def engine_row(others, k=0, together=True):
    """Logits at index 17 with other chats in the batch. The first k tokens are reread with the prompt."""
    engine = Engine(model)
    items = [(prompt + BEGINNING[:k], 65)] + [(p, len(p) + n) for p, n in others]
    # The engine's order is that of the submitted chats: ours is the third.
    items = items[1:3] + items[:1] + items[3:]
    mine = min(2, len(others))
    opened = [engine.open(min(128, size + 40)) for _, size in items]
    pending = [list(ids) for ids, _ in items]
    for index in range(k, 18):
        if together or index > k:
            logits = engine.forward(list(zip(opened, pending)))
        else:
            logits = torch.cat([engine.forward([(row, ids)]) for row, ids in zip(opened, pending)])
        pending = [[token] for token in logits.argmax(-1).tolist()]
        if index < 17:
            pending[mine] = [BEGINNING[index]]
    return logits[mine]


def limited(count):
    others = [chat for number, chat in enumerate(chats) if number != 2 and len(chat[0]) < 40]
    return others[:count]


for name, call in (("generate()", lambda: run(model, prompt, 18)[1][-1]), ("engine, 7 others", lambda: engine_row(limited(7)))):
    # Do repeats in one process agree, whatever the memory addresses are?
    kept, results = [], {}
    for size in range(20):
        kept.append(torch.zeros(16 * size + 1))
        row = call()
        gap = f"{(row[49] - row[152]).item():+.4e}"
        results[gap] = results.get(gap, 0) + 1
    print(f"20 repeats of {name}: gap49-152 {results}")
for count in (0, 1, 2, 3, 4, 5, 7, 9, 12, 15):
    show(f"engine, {count} others", engine_row(limited(count)))
show("engine, 15 others, prompts apart", engine_row(limited(15), together=False))
resumed = [run(model, prompt + BEGINNING[:k], 18 - k)[1][-1] for k in range(18)]
for k, row in enumerate(resumed):
    show(f"generate() after rereading {k}", row)
for k in (1, 5, 12, 16, 17):
    show(f"engine, reread {k}, 7 others", engine_row(limited(7), k))

# Every chat of all three seeds: alone against alone in the engine and in batches of 16.
worst, flips, narrow, total = (0,), [], [], 0
for seed in range(0 if QUICK else 3):
    everyone = submitted(seed)
    references = [run(model, p, n) for p, n in everyone]
    narrow += [(row.topk(2).values.diff().neg().item(), seed, number, index)
               for number, (_, rs) in enumerate(references) for index, row in enumerate(rs)]
    for size in (1, 16):
        for begin in range(0, len(everyone), size):
            group = range(begin, min(begin + size, len(everyone)))
            engine = Engine(model)
            opened = {n: engine.open(len(everyone[n][0]) + everyone[n][1]) for n in group}
            pending = {n: list(everyone[n][0]) for n in group}
            index = 0
            while pending:
                logits = engine.forward([(opened[n], ids) for n, ids in pending.items()])
                for row, n in zip(logits, list(pending)):
                    want, reference = references[n]
                    difference = (row - reference[index]).abs().max().item()
                    total += 1
                    worst = max(worst, (difference, seed, n, index, size))
                    if int(row.argmax()) != want[index]:
                        flips.append((seed, n, index, size, want[index], int(row.argmax()),
                                      reference[index].topk(2).values.diff().neg().item()))
                    pending[n] = [want[index]]
                    if index + 1 == len(want):
                        del pending[n]
                        engine.close(opened[n])
                index += 1
if not QUICK:
    print(f"all chats: {total} rows, largest logit difference (value, seed, chat, index, batch) {worst}")
    print("smallest gaps (gap, seed, chat, index):", [(f"{g:.3e}", *w) for g, *w in sorted(narrow)[:5]])
    print("FLIPS (seed, chat, index, batch, alone, engine, gap alone):", flips or "none")


def trace(call):
    """Outputs of every submodule, for our chat's last token of every pass."""
    seen, hooks = [], []
    for name, module in model.named_modules():
        if name and not list(module.children()):
            hooks.append(module.register_forward_hook(lambda m, i, o, name=name: seen.append((name, o))))
    result = call()
    for hook in hooks:
        hook.remove()
    return seen, result


# Where do the two ways first differ? Compare the engine with 15 others against generate().
plain, _ = trace(lambda: run(model, prompt, 18))
batched, _ = trace(lambda: engine_row(limited(15)))
per_pass, reported = len(plain) // 18, set()
for number, ((name, a), (_, b)) in enumerate(zip(plain, batched, strict=True)):
    index = number // per_pass
    if a.shape[-1] != b.shape[-1] or a.dim() != 3 or b.dim() != 3:
        a, b = a.reshape(-1, a.shape[-1])[-1:], b.reshape(-1, b.shape[-1])[2:3]
    else:
        a, b = a[0, :13] if index == 0 else a[0], b[2, :13] if index == 0 else b[2]
    difference = (a - b).abs().max().item() if a.shape == b.shape else float("nan")
    if difference and index not in reported and index in (0, 1, 17):
        reported.add(index)
        print(f"first difference in the pass for index {index}: {name}, {difference:.3e} (values up to {a.abs().max():.3g})")
print()
