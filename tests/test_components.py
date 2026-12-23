"""Small mathematical checks that do not require model weights."""
import pytest
import torch

from secondwind.model import Attention, QwenForCausalLM, RMSNorm, apply_rope, causal_attention, rope_angles

from tiny import TINY_CONFIG


def test_rms_norm_matches_definition():
    x = torch.tensor([[1.0, 2.0, -3.0, 4.0]])
    layer = RMSNorm(4, 1e-6)
    expected = x / torch.sqrt(torch.mean(x.square(), dim=-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(layer(x), expected)


def test_rope_preserves_length_and_position_zero():
    torch.manual_seed(0)
    q = torch.randn(1, 2, 3, 4)
    k = torch.randn(1, 1, 3, 4)
    rotated_q, rotated_k = apply_rope(q, k, *rope_angles(4, 10_000.0, 0, 3))
    torch.testing.assert_close(rotated_q[..., 0, :], q[..., 0, :])
    torch.testing.assert_close(rotated_k[..., 0, :], k[..., 0, :])
    torch.testing.assert_close(rotated_q.norm(dim=-1), q.norm(dim=-1))
    torch.testing.assert_close(rotated_k.norm(dim=-1), k.norm(dim=-1))


def test_attention_does_not_see_future_tokens():
    torch.manual_seed(0)
    attention = Attention({"hidden_size": 8, "num_attention_heads": 2,
                           "num_key_value_heads": 1}).eval()
    rotary, causal = rope_angles(4, 10_000.0, 0, 4), causal_attention(0, 4)
    original = torch.randn(1, 4, 8)
    changed = original.clone()
    changed[:, 2:, :] += 100
    with torch.inference_mode():
        before = attention(original, rotary, causal)
        after = attention(changed, rotary, causal)
    torch.testing.assert_close(before[:, :2, :], after[:, :2, :], atol=1e-6, rtol=0)
    assert not torch.allclose(before[:, 2:, :], after[:, 2:, :])


def slow_attention(q, k, v, offset):
    """The original step-by-step attention, kept as the reference for the fast one."""
    scores = q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5
    rows = torch.arange(offset, offset + q.shape[-2])
    future = torch.arange(k.shape[-2])[None, :] > rows[:, None]
    return torch.softmax(scores.masked_fill(future, float("-inf")), dim=-1) @ v


@pytest.mark.parametrize("offset, length", [(0, 1), (0, 9), (6, 1), (6, 5)])
def test_fast_attention_matches_the_original(offset, length):
    torch.manual_seed(1)
    q = torch.randn(1, 4, length, 16)
    k, v = torch.randn(2, 1, 4, offset + length, 16)
    fast = torch.nn.functional.scaled_dot_product_attention(q, k, v, **causal_attention(offset, length))
    torch.testing.assert_close(fast, slow_attention(q, k, v, offset), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("hidden, heads, layers, record_bytes", [
    (896, 14, 24, 24576), (1536, 12, 28, 57344), (2048, 16, 36, 73728),
], ids=["0.5B", "1.5B", "3B"])
def test_backup_size_per_token_of_each_model_size(hidden, heads, layers, record_bytes):
    config = {**TINY_CONFIG, "hidden_size": hidden, "num_attention_heads": heads, "num_key_value_heads": 2,
              "num_hidden_layers": layers, "max_position_embeddings": 32768}
    with torch.device("meta"):
        model = QwenForCausalLM(config)
    model.weights_checksum = "not loaded"
    assert model.cache_spec()["record_bytes"] == record_bytes
