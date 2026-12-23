"""Greedy decoding for one sequence with a KV cache."""
import torch


@torch.inference_mode()
def generate(model, prompt_ids, max_new_tokens, stop_id=None, cache=None):
    """Yield (token, logits) for each new token, where logits is the row it was chosen from.

    The first call processes the whole prompt; each later call processes only the
    token just yielded. The last token is never processed, so the cache needs one
    slot less than prompt + output. A stop token is yielded, then generation ends.

    To resume an interrupted reply, pass prompt + the tokens already produced. If a cache is
    given, the positions it already holds are not processed again.
    """
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    device = model.model.embed_tokens.weight.device
    if cache is None:
        cache = model.create_cache(len(prompt_ids) + max_new_tokens - 1)
    pending = list(prompt_ids[cache.length:])
    for _ in range(max_new_tokens):
        ids = torch.tensor([pending], dtype=torch.long, device=device)
        logits = model(ids, cache=cache, last_logits_only=True)[0, -1]
        token = int(logits.argmax())
        yield token, logits
        if token == stop_id:
            return
        pending = [token]
