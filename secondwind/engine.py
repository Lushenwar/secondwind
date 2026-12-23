"""Runs the model for many chats at once. It knows rows and tokens, not requests or backups."""
import torch


class Engine:
    """Every open chat has a row, which behaves like a KVCache: length, capacity, device, records, load_prefix."""

    def __init__(self, model):
        self.model = model

    def open(self, capacity):
        """Return an empty row. Raise ValueError if `capacity` exceeds the model's context."""
        return self.model.create_cache(capacity)

    def close(self, row):
        """Release a row. The other rows stay valid."""

    @torch.inference_mode()
    def forward(self, batch):
        """Run [(row, new token IDs), ...] and return each row's next-token logits, [rows, vocabulary].

        Every row gains its new tokens. If anything fails, no row has changed.
        """
        # ponytail: one pass per chat, a placeholder with the final interface.
        device, lengths = self.model.model.embed_tokens.weight.device, [row.length for row, _ in batch]
        try:
            return torch.cat([self.model(torch.tensor([ids], device=device), cache=row, last_logits_only=True)[:, -1]
                              for row, ids in batch])
        except BaseException:
            for (row, _), length in zip(batch, lengths):
                row.length = length
            raise
