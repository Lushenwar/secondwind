"""A worker process: loads the model, then answers one request at a time."""
import os
import signal

from secondwind.cpu import configure_cpu
from secondwind.generate import generate
from secondwind.protocol import Done, Failed, Ready, Token


def serve(load, commands, events):
    """Run until the router closes the command pipe. `load` returns the model."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is for the router, which then stops us.
    configure_cpu()
    model = load()
    try:
        events.send(Ready(os.getpid()))
        while True:
            answer(model, commands.recv(), events)
    except (EOFError, BrokenPipeError):
        return  # The router is gone.


def answer(model, request, events):
    name = request.request_id, request.attempt
    index = len(request.logged)
    try:
        # Rereading prompt + logged tokens rebuilds the KV cache the dead worker had.
        # Its first output is the next new token, so nothing is sent twice.
        for token, _ in generate(model, request.prompt_ids + request.logged,
                                 request.max_new_tokens - index, request.stop_id):
            events.send(Token(*name, index, token))
            index += 1
    except OSError:
        raise
    except Exception as error:
        events.send(Failed(*name, f"{type(error).__name__}: {error}"))
    else:
        events.send(Done(*name, index))
