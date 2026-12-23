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
