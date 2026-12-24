"""One worker with many chats, driven directly through its pipes."""
import multiprocessing
import os
import signal
from types import SimpleNamespace

import pytest

import secondwind.worker
from resume_check import run
from secondwind import heartbeat
from secondwind import worker as worker_module
from secondwind.engine import Engine
from secondwind.protocol import Cancel, Done, Failed, Ready, Request, Started, Token
from secondwind.worker import Chat, Worker, serve, warm_up
from tiny import make_varied_model


@pytest.fixture(scope="module")
def model():
    return make_varied_model()


@pytest.fixture(scope="module")
def worker():
    context = multiprocessing.get_context("spawn")
    commands, send = context.Pipe(duplex=False)
    receive, events = context.Pipe(duplex=False)
    process = context.Process(target=serve, args=(make_varied_model, commands, events, heartbeat.new_heartbeat()))
    process.start()
    commands.close()
    events.close()
    assert isinstance(receive.recv(), Ready)
    yield send, receive
    send.close()
    process.join(10)
    assert process.exitcode == 0


def finish(receive, names, on_token=lambda message: None):
    """Collect tokens by chat until every named chat is over. Indexes must have no gap and no repeat."""
    replies, ends, order = {name: [] for name in names}, {}, []
    while len(ends) < len(names):
        message = receive.recv()
        if isinstance(message, Token):
            assert message.index == len(replies[message.request_id])
            replies[message.request_id].append(message.token_id)
            order.append(message.request_id)
            on_token(message)
        elif not isinstance(message, Started):
            ends[message.request_id] = message
    return replies, ends, order


def request(name, prompt, limit, stop_id=None):
    return Request(name, 1, prompt, [], limit, stop_id)


def test_sixteen_chats_of_different_lengths_are_written_together(worker, model):
    send, receive = worker
    chats = {f"c{n}": ([n + 1] * (3 * n + 1), 5 + 3 * n) for n in range(16)}
    process, = multiprocessing.active_children()
    os.kill(process.pid, signal.SIGSTOP)  # So that all requests are there at once, however slowly we send them.
    for name, (prompt, limit) in chats.items():
        send.send(request(name, prompt, limit))
    os.kill(process.pid, signal.SIGCONT)
    replies, ends, order = finish(receive, chats)
    for name, (prompt, limit) in chats.items():
        assert replies[name] == run(model, prompt, limit)[0], name
        assert ends[name] == Done(name, 1, limit)
    assert len(set(order[:40])) == 16  # Nobody waits for a whole reply of someone else.


def test_a_chat_joins_while_another_is_being_written(worker, model):
    send, receive = worker
    seen = []

    def on_token(message):
        seen.append(message.request_id)
        if message.request_id == "long" and message.index == 5:
            send.send(request("late", [7, 8], 6))

    send.send(request("long", [1, 2, 3], 100))
    replies, _, _ = finish(receive, ["long", "late"], on_token)
    assert replies == {"long": run(model, [1, 2, 3], 100)[0], "late": run(model, [7, 8], 6)[0]}
    assert seen[-1] == "long"  # The late one finished first.


def test_cancel_and_failure_touch_only_their_own_chat(worker, model):
    send, receive = worker

    def on_token(message):
        if message.request_id == "good" and message.index == 3:
            send.send(Cancel("unwanted", 1))
            send.send(Cancel("never seen", 1))
            send.send(request("too long", [1], 1000))

    send.send(request("unwanted", [4], 120))
    send.send(request("good", [5, 6], 80))
    replies, ends = {"unwanted": [], "good": [], "too long": []}, {}
    while len(ends) < 2:
        message = receive.recv()
        if isinstance(message, Token):
            replies[message.request_id].append(message.token_id)
            on_token(message)
        elif not isinstance(message, Started):
            ends[message.request_id] = message
    assert replies["good"] == run(model, [5, 6], 80)[0]
    assert isinstance(ends["too long"], Failed) and "context length" in ends["too long"].reason
    assert len(replies["unwanted"]) < 120 and "unwanted" not in ends


def prompt_passes(model, lengths):
    """Prompt lengths of each pass, for chats that arrive together in this order."""
    worker, passes = Worker(model, None, None, None), []
    for n, length in enumerate(lengths):
        chat = Chat(request(f"c{n}", [1] * length, 2))
        chat.row = worker.engine.open(length + 1)
        chat.loaded = True
        worker.chats.append(chat)
    while prompts := worker.next_prompts():
        passes.append([len(chat.pending) for chat in prompts])
        worker.engine.forward([(chat.row, chat.pending) for chat in prompts])
        for chat in prompts:
            chat.token_ids.append(0)
    return passes


def test_prompts_of_similar_length_share_a_pass(model, monkeypatch):
    assert prompt_passes(model, [10, 12, 15, 20]) == [[10, 12, 15, 20]]
    assert prompt_passes(model, [5, 6, 100, 90]) == [[5, 6], [100, 90]]  # The short ones do not wait for the long ones.
    assert prompt_passes(model, [100, 5, 6, 90]) == [[100], [5, 6], [90]]  # Nobody is overtaken.
    monkeypatch.setattr(secondwind.worker, "PASS_TOKENS", 40)
    assert prompt_passes(model, [10, 12, 15, 90]) == [[10, 12], [15], [90]]  # A chat alone is always tried.


def test_warm_up_runs_batched_passes_and_leaves_nothing(model, monkeypatch):
    batches, engines, original = [], [], secondwind.worker.Engine.compute

    def compute(engine, batch):
        engines.append(engine)
        batches.append([(row.length, len(ids)) for row, ids in batch])
        return original(engine, batch)
    monkeypatch.setattr(secondwind.worker.Engine, "compute", compute)
    warm_up(model, model.cache_spec())
    assert batches == [[(0, 8), (0, 8)], [(8, 1), (4, 1)]]
    assert engines[0].pool_bytes == 0


def test_a_short_chat_writes_again_before_long_backups_are_loaded(monkeypatch):
    """After a crash a short chat must not wait for the backups of all the long ones."""
    model, sent = make_varied_model(), []
    script = [request(f"c{number}", [number + 1] * length, 5)._replace(backup="a segment")
              for number, length in enumerate([4, 6, 40, 50])]

    class Pipe:
        def poll(self, timeout=0):
            return bool(script)

        def recv(self):
            if not script:
                raise EOFError
            return script.pop(0)

    def restore(request, spec, token_ids, row):
        """A complete backup: everything but the last token is there."""
        source = Engine(model).open(row.capacity)
        source.engine.forward([(source, token_ids[:-1])])
        row.load_prefix(source.records(0, len(token_ids) - 1))
        return None, len(token_ids) - 1, ""

    monkeypatch.setattr(worker_module, "open_backup", restore)
    events = SimpleNamespace(send=sent.append)
    with pytest.raises(EOFError):
        worker_module.Worker(model, None, Pipe(), events).run()
    order = [(type(message).__name__, message.request_id) for message in sent]
    assert order[:4] == [("Started", "c0"), ("Started", "c1"), ("Token", "c0"), ("Token", "c1")]
    for number, length in enumerate([4, 6, 40, 50]):
        tokens = [message.token_id for message in sent if isinstance(message, Token) and message.request_id == f"c{number}"]
        assert tokens == run(model, [number + 1] * length, 5)[0]


def test_an_unknown_token_id_never_reaches_the_model(monkeypatch):
    """On a GPU it would end the worker, and then the next one, with all their chats."""
    model, sent, seen = make_varied_model(), [], []
    monkeypatch.setattr(model.model.embed_tokens, "forward", lambda ids: seen.append(ids))
    worker = Worker(model, None, None, SimpleNamespace(send=sent.append))
    worker.chats = [Chat(request("large", [1, len(model.model.embed_tokens.weight)], 5)), Chat(request("negative", [-1], 5))]
    worker.start_chats()
    worker.step(worker.next_prompts())
    worker.step([chat for chat in worker.chats])
    assert [message.request_id for message in sent if isinstance(message, Failed) and "token ID" in message.reason] == ["large", "negative"]
    assert not seen and not worker.chats
