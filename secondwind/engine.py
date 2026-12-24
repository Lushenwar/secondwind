"""Runs the model for many chats at once. It knows rows and tokens, not requests or backups."""
import torch
from torch.nn import functional as F

from secondwind.kv_cache import KVCache
from secondwind.model import repeat_kv, rope_at

MASK_ELEMENTS = 2 ** 26  # largest mask when a chat catches up by many tokens: 256 MB in float32


class Row(KVCache):
    """One chat's part of the engine's pool. It has a KVCache's interface but no storage of its own."""

    def __init__(self, engine, capacity):
        if capacity < 1:
            raise ValueError("Cache capacity must be positive")
        self.engine, self.capacity, self.length = engine, capacity, 0
        self.index = None  # where the chat is in the pool; changes when another chat leaves
        self.device, self.dtype = engine.device, engine.dtype
        self._pending_length = None

    def records(self, start, end):
        return torch.stack([pool[:, self.index, :, start:end].permute(2, 0, 1, 3) for pool in self.engine.pools], 2)

    def _store(self, pair):
        for pool, layer in zip(self.engine.pools, pair.unbind(1), strict=True):
            pool[:, self.index, :, :layer.shape[2]].copy_(layer)


class Engine:
    """Every open chat has a row in one pool per layer, [key/value, rows, KV heads, positions, head dim].

    Rows 0 .. n-1 belong to the n open chats, so attention can read a plain view of the pool.
    Nothing past a row's length counts, but it must be finite: attention multiplies it by zero.
    """

    def __init__(self, model):
        self.model = model
        weight, attention = model.model.embed_tokens.weight, model.model.layers[0].self_attn
        self.device, self.dtype = weight.device, weight.dtype
        self.kv_heads, self.head_dim = attention.num_kv_heads, attention.head_dim
        self.copies = attention.num_heads // attention.num_kv_heads
        self.rows = []
        self._release()

    @property
    def pool_bytes(self):
        return sum(pool.nbytes for pool in self.pools)

    def open(self, capacity):
        """Return an empty row. Raise ValueError if `capacity` exceeds the model's context."""
        if capacity > self.model.max_positions:
            raise ValueError("Cache capacity exceeds the configured context length")
        row = Row(self, capacity)
        self.rows.append(row)
        try:
            self._make_room()
        except BaseException:
            self.rows.pop()
            if not self.rows:
                self._release()
            raise
        row.index = len(self.rows) - 1
        return row

    def close(self, row):
        """Release a row. The other rows stay valid."""
        if row.engine is not self:
            raise ValueError("Not an open row")
        last = self.rows[-1]
        if last is not row:
            for pool in self.pools:
                pool[:, row.index, :, :last.length].copy_(pool[:, last.index, :, :last.length])
            self.rows[row.index], last.index = last, row.index
        self.rows.pop()
        row.engine = None  # Any later use is an error instead of a look into someone else's chat.
        if not self.rows:
            self._release()

    def _release(self):
        """Hold no memory while there is no chat: another worker may need it."""
        self.pools = [self._new_pool(0, 0) for _ in self.model.model.layers]
        self._return_freed_memory()

    def _new_pool(self, rows, positions):
        return torch.zeros(2, rows, self.kv_heads, positions, self.head_dim, device=self.device, dtype=self.dtype)

    def _return_freed_memory(self):
        if self.device.type == "cuda":
            torch.cuda.empty_cache()  # PyTorch would keep it for itself, out of reach of the other worker.

    def _make_room(self):
        """Make every pool large enough for the open rows. Only one layer exists twice at any moment.

        The new size depends on the chats that are open now, not on the old size, so what a long
        chat needed is given up at the next change. If memory runs out, some layers are larger
        than others, which is harmless.
        """
        rows, positions = len(self.rows), max(row.capacity for row in self.rows)
        used = max(row.length for row in self.rows)
        # Steps of four rows, so that 16 chats joining one by one do not copy the pool 15 times.
        roomy = rows if rows <= 2 else (rows + 3) // 4 * 4
        changed = False
        for index, old in enumerate(self.pools):
            if old.shape[1] >= rows and old.shape[3] >= positions:
                continue
            try:
                new = self._new_pool(roomy, positions)
            except torch.OutOfMemoryError:
                new = self._new_pool(rows, positions)
            new[:, :rows - 1, :, :used] = old[:, :rows - 1, :, :used]
            self.pools[index] = new
            changed = True
        if changed:
            self._return_freed_memory()

    def last_records(self, rows):
        """Each row's newest position as one block, [rows, key/value, layers, KV heads, head dim]."""
        if not all(row.engine is self and row.length for row in rows):
            raise ValueError("Expected open rows that are not empty")
        where, last = torch.tensor([[row.index, row.length - 1] for row in rows], device=self.device).T
        return torch.stack([pool[:, where, :, last] for pool in self.pools], 2)

    def forward(self, batch):
        """Run [(row, new token IDs), ...] and return each row's next-token logits, [rows, vocabulary].

        Every row gains its new tokens. If anything fails, no row has changed.
        """
        logits = self.compute(batch)
        for row, ids in batch:
            row.length += len(ids)
        return logits

    @torch.inference_mode()
    def compute(self, batch):
        """The work of `forward`. It writes only past the end of each row, so the rows have not changed yet."""
        self._check(batch)
        # A pass is a list of (place in the batch, row, first position, token IDs).
        first = [(place, row, 0, ids) for place, (row, ids) in enumerate(batch) if not row.length]
        later = [(place, row, row.length, ids) for place, (row, ids) in enumerate(batch) if row.length]
        order, hidden = [], []

        def run(tokens, kind):
            states = self._run(tokens, kind)
            done = [n for n, (place, _, start, ids) in enumerate(tokens)
                    if start + len(ids) == batch[place][0].length + len(batch[place][1])]
            order.extend(tokens[n][0] for n in done)
            hidden.append(states if len(done) == len(tokens) else states[done])

        if first:
            run(first, FirstPass)
        if later:
            # Almost always one pass of one token each. A chat whose backup was behind has more.
            longest = max(len(ids) for *_, ids in later)
            positions = max(start + len(ids) for _, _, start, ids in later)
            size = max(1, MASK_ELEMENTS // (len(self.rows) * self.copies * positions))
            for begin in range(0, longest, size):
                run([(place, row, start + begin, ids[begin:begin + size])
                     for place, row, start, ids in later if len(ids) > begin], CachedPass)
        hidden = torch.cat(hidden)
        if order != sorted(order):
            hidden = hidden[torch.tensor(order, device=self.device).argsort()]
        # Qwen ties the language-model head to the input embeddings.
        return F.linear(hidden, self.model.model.embed_tokens.weight)

    def _check(self, batch):
        if not batch or not all(len(ids) for _, ids in batch):
            raise ValueError("Expected nonempty token IDs for at least one row")
        if len({id(row) for row, _ in batch}) < len(batch):
            raise ValueError("Each row may appear only once")
        vocabulary = len(self.model.model.embed_tokens.weight)
        for row, ids in batch:
            if min(ids) < 0 or max(ids) >= vocabulary:
                raise ValueError("Unknown token ID")  # On a GPU, looking it up would break the whole process.
            if row.engine is not self:
                raise ValueError("Not an open row")
            if row.length + len(ids) > row.capacity:
                raise ValueError("Cache capacity exceeded")

    def _run(self, tokens, kind):
        """Send one right-padded pass through the layers. Return the state behind each row's last token."""
        width = max(len(ids) for *_, ids in tokens)
        # One small transfer for everything the pass needs to know.
        packed = torch.tensor([[row.index, start, len(ids), *ids, *[0] * (width - len(ids))]
                               for _, row, start, ids in tokens]).to(self.device)
        rows, starts, counts, ids = packed[:, 0], packed[:, 1], packed[:, 2], packed[:, 3:]
        positions = starts[:, None] + torch.arange(width, device=self.device)
        decoder = self.model.model
        hidden = decoder.embed_tokens(ids)
        cos, sin = rope_at(self.head_dim, decoder.theta, positions, dtype=self.dtype)
        rotary = cos[:, None], sin[:, None]  # the same for every head
        this_pass = kind(self, tokens, rows, positions, starts + counts)
        for index, layer in enumerate(decoder.layers):
            hidden = layer(hidden, rotary, None, cache=this_pass, layer_index=index)
        return decoder.norm(hidden[torch.arange(len(tokens), device=self.device), counts - 1])


class FirstPass:
    """Attention for rows that are still empty: plainly causal, so the fastest kernel needs no mask.

    Padding is on the right, where no real token looks. Its keys are stored past the row's length.
    """

    def __init__(self, engine, tokens, rows, positions, ends):
        self.pools, self.copies, self.rows = engine.pools, engine.copies, rows

    def attend(self, layer_index, q, k, v):
        self.pools[layer_index][:, self.rows, :, :k.shape[2]] = torch.stack((k, v))
        return F.scaled_dot_product_attention(q, repeat_kv(k, self.copies), repeat_kv(v, self.copies), is_causal=True)


class CachedPass:
    """Attention for rows that already hold something: one call over a view of the pool, copying no cache.

    The view runs from the first to the last row taking part. A row in between that does not take
    part gets a query of zeros, and its result is dropped.
    """

    def __init__(self, engine, tokens, rows, positions, ends):
        self.pools, self.copies = engine.pools, engine.copies
        indexes = [row.index for _, row, _, _ in tokens]
        lengths = [start + len(ids) for _, _, start, ids in tokens]
        low, high = min(indexes), max(indexes) + 1
        self.view = slice(low, high), slice(None), slice(max(lengths))
        self.places = None if indexes == list(range(low, high)) else rows - low
        width = positions.shape[1]
        # Padding is not stored: past the row's capacity there may be no room for it.
        self.real = None
        if any(len(ids) < width for *_, ids in tokens):
            self.real = (positions < ends[:, None]).flatten().nonzero()[:, 0]
        self.where = self._real(rows[:, None].expand(-1, width)), self._real(positions)
        self.mask = None
        if width > 1 or min(lengths) < max(lengths):
            # Padding sees what the row's last token sees; its result is never used.
            newest = self._spread(torch.minimum(positions, ends[:, None] - 1))
            hidden = torch.arange(max(lengths), device=rows.device) > newest[:, None, :, None]
            if width > 1:
                hidden = hidden.repeat(1, 1, self.copies, 1)
            self.mask = torch.zeros(hidden.shape, device=rows.device, dtype=engine.dtype)
            self.mask.masked_fill_(hidden, float("-inf"))

    def _real(self, x):
        """[rows, tokens, ...] to [real tokens, ...]"""
        x = x.flatten(0, 1)
        return x if self.real is None else x[self.real]

    def _spread(self, x):
        """Put each row's part where the row is in the view."""
        if self.places is None:
            return x
        spread = x.new_zeros(self.view[0].stop - self.view[0].start, *x.shape[1:])
        spread[self.places] = x
        return spread

    def attend(self, layer_index, q, k, v):
        pool = self.pools[layer_index]
        rows, positions = self.where
        pool[:, rows, :, positions] = self._real(torch.stack((k, v), 2).permute(0, 3, 2, 1, 4))
        keys, values = pool[(slice(None), *self.view)]
        # The query heads that share a KV head become extra queries to it, so no key is repeated.
        q = self._spread(q)
        shared = q.reshape(q.shape[0], keys.shape[1], -1, q.shape[3])
        out = F.scaled_dot_product_attention(shared, keys, values, attn_mask=self.mask).reshape(q.shape)
        return out if self.places is None else out[self.places]
