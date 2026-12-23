"""A worker process: loads the model, then answers one request at a time."""
import os
import signal

from secondwind.cpu import configure_cpu
from secondwind.generate import generate
from secondwind.kv_copy import open_backup
from secondwind.protocol import Done, Failed, Ready, Started, Token


def serve(load, commands, events):
    """Run until the router closes the command pipe. `load` returns the model."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is for the router, which then stops us.
    configure_cpu()
    model = load()
    spec = model.cache_spec()
    # Warm up before reporting ready, so a takeover does not pay for first-use costs.
    for _ in generate(model, [0], 2):
        pass
    try:
        events.send(Ready(os.getpid(), spec))
        while True:
            answer(model, spec, commands.recv(), events)
    except (EOFError, BrokenPipeError):
        return  # The router is gone.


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
                backup.save(token_ids, cache)
            # Sent only after the backup, so every token the user has seen can be restored.
            events.send(Token(*name, index, token))
            token_ids.append(token)
            index += 1
    except OSError:
        raise
    except Exception as error:
        events.send(Failed(*name, f"{type(error).__name__}: {error}"))
    else:
        events.send(Done(*name, index))
    finally:
        if backup is not None:
            backup.close()
