"""A deliberately simple Qwen2 transformer forward pass.

Inputs are unpadded token IDs of shape [batch, sequence]. The return value is
float32 logits [batch, sequence, vocabulary]. An optional KV cache supports one
sequence at a time. There is no dropout, sampling, or padding mask.
"""
import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F

from secondwind.kv_cache import KVCache


class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x):
        # Compute the variance in float32 even if lower precision is added later.
        normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return self.weight * normalized.to(x.dtype)


def rope_at(dim, theta, positions, *, dtype=torch.float32):
    """Return cos and sin [*positions.shape, dim] for absolute positions."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, device=positions.device, dtype=torch.float32) / dim))
    angles = positions[..., None].float() * inv_freq
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos().to(dtype), angles.sin().to(dtype)


def rope_angles(dim, theta, offset, length, *, device=None, dtype=torch.float32):
    """Return cos and sin [length, dim] for absolute positions offset .. offset + length - 1."""
    return rope_at(dim, theta, torch.arange(offset, offset + length, device=device), dtype=dtype)


def apply_rope(q, k, cos, sin):
    """Rotate each query and key head by its position's angles."""
    def rotate_half(x):
        first, second = x.chunk(2, dim=-1)
        return torch.cat((-second, first), dim=-1)

    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


def causal_attention(offset, length, *, device=None):
    """Arguments that make scaled_dot_product_attention causal for `length` tokens after `offset`.

    The two common cases need no mask tensor, which lets PyTorch use its fastest kernels:
    one new token sees everything cached, and a first pass is plainly causal.
    """
    if length == 1:
        return {}
    if offset == 0:
        return {"is_causal": True}
    rows = torch.arange(offset, offset + length, device=device)
    columns = torch.arange(offset + length, device=device)
    return {"attn_mask": columns[None, :] <= rows[:, None]}


def repeat_kv(x, copies):
    """GQA: each KV head serves a consecutive group of query heads."""
    return x.repeat_interleave(copies, dim=1)


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_heads = config["num_attention_heads"]
        self.num_kv_heads = config["num_key_value_heads"]
        self.head_dim = config["hidden_size"] // self.num_heads
        self.q_proj = nn.Linear(config["hidden_size"], self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(config["hidden_size"], self.num_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(config["hidden_size"], self.num_kv_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config["hidden_size"], bias=False)

    def forward(self, x, rotary, causal, cache=None, layer_index=None):
        batch, length, _ = x.shape
        q = self.q_proj(x).view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, length, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, length, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, k, *rotary)
        if causal is None:  # A pass of the batching engine knows itself what each token may see.
            attended = cache.attend(layer_index, q, k, v)
        else:
            if cache is not None:
                k, v = cache.append_layer(layer_index, k, v)
            copies = self.num_heads // self.num_kv_heads
            attended = F.scaled_dot_product_attention(q, repeat_kv(k, copies), repeat_kv(v, copies), **causal)
        return self.o_proj(attended.transpose(1, 2).reshape(batch, length, -1))


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden, intermediate = config["hidden_size"], config["intermediate_size"]
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden, eps = config["hidden_size"], config["rms_norm_eps"]
        self.self_attn = Attention(config)
        self.mlp = MLP(config)
        self.input_layernorm = RMSNorm(hidden, eps)
        self.post_attention_layernorm = RMSNorm(hidden, eps)

    def forward(self, x, rotary, causal, cache=None, layer_index=None):
        x = x + self.self_attn(self.input_layernorm(x), rotary, causal, cache=cache, layer_index=layer_index)
        return x + self.mlp(self.post_attention_layernorm(x))


class Decoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = nn.Embedding(config["vocab_size"], config["hidden_size"])
        self.layers = nn.ModuleList(DecoderLayer(config) for _ in range(config["num_hidden_layers"]))
        self.norm = RMSNorm(config["hidden_size"], config["rms_norm_eps"])
        self.head_dim = config["hidden_size"] // config["num_attention_heads"]
        self.theta = config["rope_theta"]

    def forward(self, token_ids, cache=None):
        hidden = self.embed_tokens(token_ids)
        # Every layer sees the same positions, so compute the angles and masking once per call.
        offset, length = cache.length if cache is not None else 0, token_ids.shape[1]
        rotary = rope_angles(self.head_dim, self.theta, offset, length, device=hidden.device, dtype=hidden.dtype)
        causal = causal_attention(offset, length, device=hidden.device)
        for index, layer in enumerate(self.layers):
            hidden = layer(hidden, rotary, causal, cache=cache, layer_index=index)
        return self.norm(hidden)


class QwenForCausalLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.get("model_type") != "qwen2" or not config.get("tie_word_embeddings"):
            raise ValueError("Expected Qwen2 with tied input/output embeddings")
        if config.get("use_sliding_window", False):
            raise ValueError("Sliding-window attention is not implemented")
        if config.get("rope_scaling") is not None or config.get("use_mrope", False):
            raise ValueError("Scaled and multimodal RoPE are not implemented")
        if config.get("hidden_act") != "silu":
            raise ValueError("Only the SiLU activation is implemented")
        if config["hidden_size"] % config["num_attention_heads"]:
            raise ValueError("hidden_size must be divisible by attention heads")
        if config["num_attention_heads"] % config["num_key_value_heads"]:
            raise ValueError("query heads must be divisible by KV heads")
        if (config["hidden_size"] // config["num_attention_heads"]) % 2:
            raise ValueError("RoPE head dimension must be even")
        self.max_positions = config["max_position_embeddings"]
        self.model = Decoder(config)
        self.weights_checksum = None  # Set by the loader.

    def create_cache(self, capacity):
        """Allocate storage for one request on the model's device and dtype."""
        if capacity > self.max_positions:
            raise ValueError("Cache capacity exceeds the configured context length")
        attention = self.model.layers[0].self_attn
        weight = self.model.embed_tokens.weight
        return KVCache(len(self.model.layers), attention.num_kv_heads, attention.head_dim,
                       capacity, device=weight.device, dtype=weight.dtype)

    def cache_spec(self):
        """Describe the KV cache and identify the weights, for checking a backup before use.

        The model ID is the checksum of the weights file, or of the weights themselves if
        the model was not loaded from a file.
        """
        model_id = self.weights_checksum
        if model_id is None:
            digest = hashlib.sha256()
            for name, parameter in self.named_parameters():
                digest.update(name.encode())
                digest.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().data)
            model_id = digest.hexdigest()
        cache = self.create_cache(1)
        shape = [2, cache.num_layers, cache.num_kv_heads, cache.head_dim]
        return {"model_id": model_id, "dtype": str(cache.dtype).removeprefix("torch."),
                "record_shape": shape, "record_bytes": math.prod(shape) * cache.dtype.itemsize,
                "max_positions": self.max_positions}

    def forward(self, token_ids, cache=None, last_logits_only=False):
        if token_ids.ndim != 2 or token_ids.shape[1] == 0:
            raise ValueError("Expected nonempty token IDs with shape [batch, sequence]")
        offset = cache.length if cache is not None else 0
        if offset + token_ids.shape[1] > self.max_positions:
            raise ValueError("Sequence exceeds the configured context length")
        if cache is not None:
            if torch.is_grad_enabled():
                raise RuntimeError("KV caching is inference-only; use torch.inference_mode()")
            if token_ids.shape[0] != 1:
                raise ValueError("KV caching supports only one sequence")
            if offset + token_ids.shape[1] > cache.capacity:
                raise ValueError("Cache capacity exceeded")
            weight = self.model.embed_tokens.weight
            attention = self.model.layers[0].self_attn
            if cache.device != weight.device or cache.dtype != weight.dtype:
                raise ValueError("Cache device and dtype must match the model")
            if (cache.num_layers != len(self.model.layers) or
                    cache.num_kv_heads != attention.num_kv_heads or cache.head_dim != attention.head_dim):
                raise ValueError("Cache dimensions must match the model")
            cache.begin_append(token_ids.shape[1])
        try:
            hidden = self.model(token_ids, cache=cache)
            if last_logits_only:
                hidden = hidden[:, -1:, :]
            # Qwen ties the language-model head to the input embeddings.
            logits = F.linear(hidden, self.model.embed_tokens.weight)
        except BaseException:
            if cache is not None:
                cache.abort_append()
            raise
        if cache is not None:
            cache.finish_append()
        return logits
