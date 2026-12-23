"""A worker process: loads the model, then answers one request at a time."""
import os
import signal

import torch

from secondwind import heartbeat as heartbeats
from secondwind.cpu import configure_cpu
from secondwind.generate import generate
from secondwind.kv_copy import checksums, open_backup
from secondwind.protocol import Done, Failed, Ready, Started, Token


def serve(load, commands, events, heartbeat):
    """Run until the router closes the command pipe. `load` returns the model."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is for the router, which then stops us.
    heartbeats.start_beating(heartbeat)
    configure_cpu()
    model = load()
    heartbeats.report_progress(heartbeat, model)
    spec = model.cache_spec()
    warm_up(model, spec)
    try:
        events.send(Ready(os.getpid(), spec))
        while True:
            answer(model, spec, commands.recv(), events)
    except (EOFError, BrokenPipeError):
        return  # The router is gone.


def warm_up(model, spec):
    """Do once what either kind of recovery does, so that a takeover pays no first-use costs.

    It is the same with and without a backup: a long first pass, a one-token pass, and a
    round trip of the KV cache through CPU memory.
    """
    on_gpu = model.model.embed_tokens.weight.device.type == "cuda"
    length = min(1024, model.max_positions - 1) if on_gpu else 8
    cache = model.create_cache(length + 1)
    for _ in generate(model, [0] * length, 2, cache=cache):
        pass
    if spec is not None:
        with torch.inference_mode():
            records = cache.records(0, length)
            checksums(records, torch.zeros(length, dtype=torch.int64), 0)
            model.create_cache(length).load_prefix(records.cpu())


def answer(model, spec, request, events):
    name = request.request_id, request.attempt
    index = len(request.logged)
    token_ids = request.prompt_ids + request.logged
    remaining = request.max_new_tokens - index
    backup = None
    try:
        cache = model.create_cache(len(token_ids) + remaining - 1)
        backup, restored, note = open_backup(request, spec, token_ids, cache)
        events.send(Started(*name, restored, note))
        # Processing the rest of prompt + logged tokens rebuilds what the backup did not have.
        # The first output is the next new token, so nothing is sent twice.
        for token, _ in generate(model, token_ids, remaining, request.stop_id, cache):
            if backup is not None:
                try:
                    backup.save(token_ids, cache)
                except torch.OutOfMemoryError:
                    # The reply matters more. What was published before stays valid for a restore.
                    backup.close()
                    backup = None
            # Sent only after the backup, so every token the user has seen can be restored.
            events.send(Token(*name, index, token))
            token_ids.append(token)
            index += 1
    except OSError:
        raise
    except Exception as error:
        # Kept short: a pipe delivers up to 4096 bytes whole or not at all, even if we freeze here.
        events.send(Failed(*name, f"{type(error).__name__}: {error}"[:800]))
    else:
        events.send(Done(*name, index))
    finally:
        if backup is not None:
            backup.close()
