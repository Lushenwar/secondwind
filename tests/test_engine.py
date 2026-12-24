"""The batching engine against the one-sequence path, which shares neither its cache nor its attention."""
import random

import pytest
import torch
from torch.nn import functional as F

from conftest import HF
from resume_check import NEW_TOKENS, run
from secondwind.engine import Engine
from secondwind.kv_cache import KVCache
from tiny import make_varied_model


@pytest.fixture(scope="module")
def model():
    return make_varied_model()


@pytest.fixture
def engine(model):
    return Engine(model)


def ids_of(length, seed=0):
    return torch.randint(256, (length,), generator=torch.Generator().manual_seed(1000 * seed + length)).tolist()


def reference(model, ids):
    """The last logits of one uncached pass."""
    with torch.inference_mode():
        return model(torch.tensor([ids]))[0, -1]


def assert_logits(model, logits, histories):
    torch.testing.assert_close(logits, torch.stack([reference(model, ids) for ids in histories]), atol=2e-4, rtol=1e-4)


def open_filled(engine, lengths, capacity=128):
    histories = [ids_of(length, seed) for seed, length in enumerate(lengths)]
    rows = [engine.open(capacity) for _ in lengths]
    engine.forward(list(zip(rows, histories)))
    return rows, histories


def snapshot(rows):
    return [(row.length, row.records(0, row.length)) for row in rows]


def assert_unchanged(rows, before):
    for row, (length, records) in zip(rows, before, strict=True):
        assert row.length == length and torch.equal(row.records(0, length), records)


@pytest.fixture
def attention_calls(monkeypatch):
    calls, original = [], F.scaled_dot_product_attention

    def counted(q, k, v, **kwargs):
        calls.append((q, k, kwargs))
        return original(q, k, v, **kwargs)
    monkeypatch.setattr(F, "scaled_dot_product_attention", counted)
    return calls


@pytest.mark.parametrize("count", range(1, 17))
def test_batched_logits_match_one_sequence_at_a_time(model, engine, count):
    lengths = random.Random(count).sample(range(1, 100), count)
    histories = [ids_of(length, seed) for seed, length in enumerate(lengths)]
    rows = [engine.open(length + 5) for length in lengths]
    batch = list(zip(rows, histories))
    assert_logits(model, engine.forward(batch), histories)
    for step in range(5):
        new = [[(7 * step + n) % 256] for n in range(count)]
        histories = [ids + more for ids, more in zip(histories, new)]
        assert_logits(model, engine.forward(list(zip(rows, new))), histories)
    assert [row.length for row in rows] == [length + 5 for length in lengths]


def test_mixed_batches_of_any_rows_and_any_number_of_tokens(model, engine):
    """New rows, one token, many tokens, some rows only, any order: whatever a late backup may cause."""
    rng = random.Random(5)
    rows, histories = [engine.open(128) for _ in range(6)], [[] for _ in range(6)]
    for _ in range(40):
        chosen = [n for n in rng.sample(range(6), rng.randint(1, 6)) if len(histories[n]) < 110]
        if not chosen:
            break
        new = [ids_of(rng.choice([1, 1, 2, 9, 17]), rng.randrange(99)) for _ in chosen]
        for n, ids in zip(chosen, new):
            histories[n] = histories[n] + ids
        logits = engine.forward([(rows[n], ids) for n, ids in zip(chosen, new)])
        assert_logits(model, logits, [histories[n] for n in chosen])


def test_catching_up_in_several_passes(model, engine, monkeypatch, attention_calls):
    monkeypatch.setattr("secondwind.engine.MASK_ELEMENTS", 3 * 2 * 50 * 8)  # Rows, heads per KV head, longest row, tokens.
    rows, histories = open_filled(engine, [20, 30, 5])
    attention_calls.clear()
    new = [ids_of(n, 50) for n in (30, 1, 8)]
    logits = engine.forward(list(zip(rows, new)))
    assert len(attention_calls) == 2 * 4  # 30 tokens, 8 per pass, in 2 layers
    assert_logits(model, logits, [old + more for old, more in zip(histories, new)])


def test_long_replies_are_exact_while_chats_join_and_leave(model, engine):
    rng, open_chats, finished = random.Random(11), [], 0
    waiting = [(ids_of(rng.randint(1, 60), seed), rng.randint(2, 68)) for seed in range(40)]
    while waiting or open_chats:
        while waiting and len(open_chats) < 16 and rng.random() < 0.4:
            prompt, limit = waiting.pop()
            open_chats.append((engine.open(len(prompt) + limit - 1), prompt, limit, []))
        if not open_chats:
            continue
        rng.shuffle(open_chats)
        batch = [(row, (prompt + reply)[row.length:]) for row, prompt, _, reply in open_chats]
        for chat, token in zip(list(open_chats), engine.forward(batch).argmax(-1).tolist()):
            row, prompt, limit, reply = chat
            reply.append(token)
            if len(reply) == limit:
                assert reply == run(model, prompt, limit)[0]
                engine.close(row)
                open_chats.remove(chat)
                finished += 1
    assert finished == 40 and engine.pool_bytes == 0


@pytest.mark.parametrize("seed", range(4))
def test_closing_in_any_order_keeps_the_others_bit_identical(model, engine, seed):
    rows, histories = open_filled(engine, [3, 40, 11, 25, 60, 1, 17])
    order = random.Random(seed).sample(range(7), 7)
    while order:
        gone = order.pop()
        kept = [rows[n] for n in order]
        before = snapshot(kept)
        engine.close(rows[gone])
        assert_unchanged(kept, before)
        assert sorted(row.index for row in kept) == list(range(len(kept)))
        if order:
            for n in order:
                histories[n] = histories[n] + [9]
            assert_logits(model, engine.forward([(row, [9]) for row in kept]), [histories[n] for n in order])
    assert engine.pool_bytes == 0


def test_growth_keeps_rows_bit_identical_and_the_pool_small(engine):
    rows, copies = [], 0
    for n in range(16):
        before, pools = snapshot(rows), list(engine.pools)
        rows.append(engine.open(20 + 5 * (n // 4)))
        assert_unchanged(rows[:-1], before)
        copies += pools[0] is not engine.pools[0]
        engine.forward([(rows[-1], ids_of(n + 1))])
        allocated, longest = engine.pools[0].shape[1], max(row.capacity for row in rows)
        assert len(rows) <= allocated < len(rows) + 4 and engine.pools[0].shape[3] == longest
    assert copies == 6  # 1, 2, 4, 8, 12 and 16 rows
    assert engine.pool_bytes == 16 * 35 * engine.model.cache_spec()["record_bytes"]


def test_what_a_long_chat_needed_is_given_up_at_the_next_change(engine):
    many = [engine.open(10) for _ in range(9)]
    for row in many[1:]:
        engine.close(row)
    engine.open(100)  # Two rows of 100 now, not twelve.
    assert engine.pools[0].shape[1] == 2 and engine.pools[0].shape[3] == 100


def fail_at_layer(monkeypatch, engine, layer, error):
    """The allocation for this layer fails, with and without spare rows."""
    original, calls = engine._new_pool, []

    def new_pool(rows, positions):
        if rows:
            calls.append(rows)
            if len(calls) > layer:
                raise error
        return original(rows, positions)
    monkeypatch.setattr(engine, "_new_pool", new_pool)


@pytest.mark.parametrize("layer", [0, 1])
@pytest.mark.parametrize("error", [torch.OutOfMemoryError("test"), RuntimeError("can't allocate memory")])
def test_no_memory_to_grow_leaves_the_open_rows_usable(model, engine, monkeypatch, layer, error):
    rows, histories = open_filled(engine, [4, 9], capacity=30)
    before = snapshot(rows)
    with monkeypatch.context() as patch:
        fail_at_layer(patch, engine, layer, error)
        with pytest.raises(type(error)):
            engine.open(100)
    assert_unchanged(rows, before)
    assert_logits(model, engine.forward([(row, [3]) for row in rows]), [ids + [3] for ids in histories])
    late = engine.open(100)
    assert_logits(model, engine.forward([(late, [1, 2])]), [[1, 2]])
    for row in [*rows, late]:
        engine.close(row)
    with monkeypatch.context() as patch:
        fail_at_layer(patch, engine, 1, error)
        with pytest.raises(type(error)):
            engine.open(5)
    assert engine.pool_bytes == 0


def test_spare_rows_are_given_up_when_memory_is_short(engine, monkeypatch):
    original = engine._new_pool

    def new_pool(rows, positions):
        if rows > 3:
            raise torch.OutOfMemoryError("test")
        return original(rows, positions)
    monkeypatch.setattr(engine, "_new_pool", new_pool)
    for _ in range(3):
        engine.open(10)
    assert engine.pools[0].shape[1] == 3


@pytest.mark.parametrize("new", [[[1], [2]], [[1, 2, 3], [4]]], ids=["decode", "catch up"])
def test_a_failed_pass_changes_no_row(model, engine, new):
    rows, histories = open_filled(engine, [6, 13])
    fresh = engine.open(20)
    before = snapshot(rows)

    def fail(*_):
        raise RuntimeError("test")
    hook = model.model.layers[1].register_forward_pre_hook(fail)
    try:
        with pytest.raises(RuntimeError, match="test"):
            engine.forward([*zip(rows, new), (fresh, [5, 6])])
    finally:
        hook.remove()
    assert_unchanged(rows, before)
    assert fresh.length == 0
    logits = engine.forward([*zip(rows, new), (fresh, [5, 6])])
    assert_logits(model, logits, [*(old + more for old, more in zip(histories, new)), [5, 6]])


def test_invalid_batches_are_rejected_before_anything_runs(engine, attention_calls):
    rows, _ = open_filled(engine, [6, 13], capacity=14)
    before = snapshot(rows)
    closed = engine.open(5)
    engine.close(closed)
    attention_calls.clear()
    for batch, reason in [([], "nonempty"), ([(rows[0], [1]), (rows[1], [])], "nonempty"),
                          ([(rows[0], [1]), (rows[1], [1, 2])], "capacity"),
                          ([(rows[0], [1]), (rows[0], [2])], "once"), ([(rows[0], [1]), (closed, [1])], "open")]:
        with pytest.raises(ValueError, match=reason):
            engine.forward(batch)
    with pytest.raises(ValueError, match="open"):
        engine.close(closed)
    for capacity, reason in [(129, "context length"), (0, "positive")]:
        with pytest.raises(ValueError, match=reason):
            engine.open(capacity)
    assert not attention_calls and len(engine.rows) == 2
    assert_unchanged(rows, before)


def test_nothing_outside_a_row_reaches_it(model):
    """Same shapes, but other neighbours, other padding and junk in every unused position."""
    def replies(neighbour, junk):
        engine = Engine(model)
        rows = [engine.open(60) for _ in range(3)]
        for pool in engine.pools:
            pool.fill_(junk)
        steps = [engine.forward([(rows[0], ids_of(7)), (rows[1], ids_of(40, neighbour)), (rows[2], ids_of(12))])]
        for pool in engine.pools:
            for row in rows:
                pool[:, row.index, :, row.length:] = junk
        steps.append(engine.forward([(rows[0], [1]), (rows[1], [neighbour]), (rows[2], [2])]))
        steps.append(engine.forward([(rows[0], [3]), (rows[2], [4])]))
        steps.append(engine.forward([(rows[0], [3]), (rows[1], ids_of(9, neighbour)), (rows[2], [4, 5])]))
        return [torch.stack((step[0], step[-1])) for step in steps]
    for one, other in zip(replies(1, 0.0), replies(2, 1e4), strict=True):
        assert torch.equal(one, other)


def test_one_attention_call_per_layer_over_a_view_of_the_pool(engine, attention_calls):
    rows, _ = open_filled(engine, range(1, 17))
    layers = len(engine.pools)
    assert len(attention_calls) == layers
    for _, _, kwargs in attention_calls:
        assert kwargs == {"is_causal": True}  # No mask tensor in a prompt pass.
    attention_calls.clear()
    engine.forward([(row, [1]) for row in reversed(rows)])
    assert len(attention_calls) == layers
    for pool, (q, k, _) in zip(engine.pools, attention_calls):
        assert k.data_ptr() == pool.data_ptr()  # Not a copy, and KV heads are not repeated:
        assert q.shape == (16, 2, 2, 16) and k.shape == (16, 2, 17, 16)


def test_only_the_last_logits_are_computed(engine, monkeypatch):
    shapes, original = [], F.linear

    def linear(x, weight, bias=None):
        if weight is engine.model.model.embed_tokens.weight:
            shapes.append(x.shape)
        return original(x, weight, bias)
    monkeypatch.setattr(F, "linear", linear)
    open_filled(engine, [50, 3, 20])
    assert shapes == [(3, 64)]


def test_records_round_trip_and_match_the_single_cache(model, engine):
    rows, histories = open_filled(engine, [30, 8, 19])
    for row, ids in zip(rows, histories):
        cache = model.create_cache(len(ids))
        with torch.inference_mode():
            model(torch.tensor([ids]), cache=cache)
        torch.testing.assert_close(row.records(0, row.length), cache.records(0, len(ids)), atol=1e-4, rtol=1e-4)
    records = rows[0].records(0, 30)
    assert list(records.shape[1:]) == model.cache_spec()["record_shape"] and records.is_contiguous()
    copy = engine.open(40)
    copy.load_prefix(records)
    assert copy.length == 30 and torch.equal(copy.records(0, 30), records)
    assert torch.equal(copy.records(11, 13), records[11:13])
    assert_logits(model, engine.forward([(copy, [5])]), [histories[0] + [5]])
    with pytest.raises(RuntimeError, match="empty"):
        copy.load_prefix(records)
    small = engine.open(29)  # The pool has room for more than this row may hold.
    with pytest.raises(ValueError, match="capacity"):
        small.load_prefix(records)
    assert small.length == 0


def test_last_records_are_the_newest_position_of_each_row(model, engine):
    rows, _ = open_filled(engine, [30, 8, 19])
    chosen = [rows[2], rows[0]]
    block = engine.last_records(chosen)
    assert list(block.shape) == [2, *model.cache_spec()["record_shape"]] and block.is_contiguous()
    for record, row in zip(block, chosen):
        assert row.engine is engine
        assert torch.equal(record, row.records(row.length - 1, row.length)[0])
    with pytest.raises(ValueError, match="not empty"):
        engine.last_records([engine.open(4)])


def test_a_row_loads_through_the_cache_class(engine):
    # The fault tests replace KVCache.load_prefix to act out a GPU without memory.
    assert type(engine.open(4)).load_prefix is KVCache.load_prefix


def test_bfloat16_on_the_cpu():
    model = make_varied_model().to(torch.bfloat16)
    engine = Engine(model)
    rows, histories = open_filled(engine, [30, 8, 19])
    for _ in range(3):
        histories = [ids + [5] for ids in histories]
        logits = engine.forward([(row, [5]) for row in rows])
        assert logits.dtype == torch.bfloat16 and rows[0].records(0, 1).dtype == torch.bfloat16
        # Rounding depends on the shape of the batch, so only roughly equal.
        expected = torch.stack([reference(model, ids) for ids in histories]).float()
        assert (logits.float() - expected).abs().max() < 0.1 * expected.abs().max()


@pytest.mark.real_weights
def test_hugging_face_replies_from_one_batch(real_model):
    engine, cases = Engine(real_model), HF["cases"]
    rows = [engine.open(len(case["prompt_ids"]) + NEW_TOKENS - 1) for case in cases]
    new, replies = [case["prompt_ids"] for case in cases], [[] for _ in cases]
    for _ in range(NEW_TOKENS):
        new = [[token] for token in engine.forward(list(zip(rows, new))).argmax(-1).tolist()]
        for reply, ids in zip(replies, new):
            reply += ids
    assert replies == [case["output_ids"] for case in cases]
