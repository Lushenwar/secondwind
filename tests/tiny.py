"""A tiny random-weight Qwen2 model: no download and almost no memory."""
import torch

from secondwind.model import QwenForCausalLM

TINY_CONFIG = {
    "model_type": "qwen2", "tie_word_embeddings": True, "hidden_act": "silu",
    "hidden_size": 8, "intermediate_size": 16, "num_attention_heads": 2,
    "num_key_value_heads": 1, "num_hidden_layers": 2, "vocab_size": 32,
    "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "max_position_embeddings": 32,
}


def make_tiny_model(seed=7, **overrides):
    torch.manual_seed(seed)
    return QwenForCausalLM({**TINY_CONFIG, **overrides}).eval()


def make_varied_model():
    """A tiny model whose replies depend on context. Same weights in every process."""
    model = make_tiny_model(hidden_size=64, intermediate_size=128, num_attention_heads=4,
                            num_key_value_heads=2, vocab_size=256, max_position_embeddings=128)
    # At their default scale the random layers barely matter and the tied output head
    # echoes one token. Larger projections give a varied reply that depends on context.
    for name, parameter in model.named_parameters():
        if "_proj" in name:
            parameter.data.mul_(4)
    return model


def make_exact_model():
    """The same in float64. Its rounding is far too small to decide between two tokens, so replies must be equal."""
    return make_varied_model().double()
