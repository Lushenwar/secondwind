"""pytest plugin and worker wrapper: writes down every row of logits that the workers compute.

At the end every recorded row is compared with the reference, the same chat generated alone in this process.
"""
import glob
import os
import pickle

import faulty_worker
from secondwind.engine import Engine
from secondwind.worker import Worker

plain_serve = faulty_worker.faulty_serve
DIR = os.environ["PROBE_DIR"]


def logged_serve(*args):
    log = open(f"{DIR}/{os.getpid()}.log", "ab", buffering=0)
    step, forward = Worker.step, Engine.forward
    current = []

    def logged_step(worker, chats, *more, **options):
        current[:] = [(chat, chat.index) for chat in chats]
        step(worker, chats, *more, **options)

    def logged_forward(engine, batch):
        before = [(row.length, len(ids), row.index) for row, ids in batch]
        logits = forward(engine, batch)
        if len(current) == len(batch):  # Not the warm-up.
            log.write(pickle.dumps([(tuple(chat.request.prompt_ids), chat.request.max_new_tokens, chat.request.attempt,
                                     tuple(chat.request.logged), index, before, place, logits[place].numpy().copy())
                                    for place, (chat, index) in enumerate(current)]))
        return logits

    Worker.step, Engine.forward = logged_step, logged_forward
    plain_serve(*args)


faulty_worker.faulty_serve = logged_serve


def records():
    for name in sorted(glob.glob(f"{DIR}/*.log")):
        with open(name, "rb") as file:
            while True:
                try:
                    batch = pickle.load(file)
                except Exception:  # The end, or a record cut off by a kill.
                    break
                for record in batch:
                    yield os.path.basename(name), record


def phase(before, place, logged):
    start, count, _ = before[place]
    if start == 0:
        kind = "reread" if logged else "prompt"
    else:
        kind = "decode" if count == 1 else "catch-up"
    return (f"{kind} chats={len(before)} start={start} new={count} row={before[place][2]} "
            f"starts={sorted(s for s, _, _ in before)} news={sorted({n for _, n, _ in before})}")


def report(title):
    import torch
    from resume_check import run
    from tiny import make_varied_model
    model, references = make_varied_model(), {}
    seen, worst, flips, smallest, reached = 0, (0,), {}, {}, {}  # flips by worker, chat and attempt
    for pid, (prompt, limit, attempt, logged, index, before, place, logits) in records():
        key, path = (prompt, limit), (pid, prompt, limit, attempt)
        if key not in references:
            references[key] = run(model, list(prompt), limit)
        tokens, rows = references[key]
        if list(logged) != tokens[:len(logged)] or (path in flips and index > flips[path][0]):
            continue  # Already on another path, so the logits cannot be compared.
        row = torch.from_numpy(logits)
        difference = (row - rows[index]).abs().max().item()
        first, second = rows[index].topk(2).values.tolist()
        seen += 1
        worst = max(worst, (difference, index, phase(before, place, logged)))
        smallest[key] = min(smallest.get(key, (9e9,)), (first - second, index))
        if len(prompt) == 13 and limit == 53 and index == 17:
            text = f"49:{row[49].item()!r} 152:{row[152].item()!r} gap49-152={(row[49] - row[152]).item():+.3e}"
            place_text = phase(before, place, logged) + f" attempt={attempt} logged={len(logged)}"
            reached.setdefault((text, " ".join(place_text.split()[:2])), []).append((pid, place_text))
        if int(row.argmax()) != tokens[index]:
            flips[path] = (index, tokens[index], int(row.argmax()), first - second,
                           f"{phase(before, place, logged)} attempt={attempt} logged={len(logged)}")
    print(f"[{title}] {seen} rows of {len(references)} chats compared; largest logit difference {worst}")
    print(f"[{title}] smallest reference gaps:", sorted((gap, index, len(key[0]), key[1])
                                                        for key, (gap, index) in smallest.items())[:4])
    for (text, kind), where in reached.items():
        print(f"[{title}] index 17 x{len(where)} {kind}: {text}; first: {where[0][1]}")
    for (pid, prompt, limit, _), flip in flips.items():
        print(f"[{title}] FLIP prompt={len(prompt)} limit={limit} index={flip[0]} pid={pid} reference={flip[1]} "
              f"router={flip[2]} reference gap={flip[3]:.3e} in {flip[4]}")
    if not flips:
        print(f"[{title}] no flips")


def pytest_unconfigure(config):
    report("router " + os.environ.get("PROBE_TITLE", ""))
