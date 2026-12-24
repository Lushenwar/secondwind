"""Which operation makes one chat alone in the engine differ from generate()? No other chats, no worker, no kill."""
import copy

import torch
from torch.nn import functional as F

import secondwind.engine as engines
from chats import BEGINNING, submitted
from resume_check import run
from secondwind.cpu import configure_cpu
from secondwind.model import repeat_kv
from tiny import make_varied_model

configure_cpu()
print("== operations", torch.backends.cpu.get_cpu_capability())
model = make_varied_model()
prompt = submitted(0)[2][0]


def show(name, row):
    print(f"{name:58} gap49-152={(row[49] - row[152]).item():+.4e} token={int(row.argmax())}")


def in_engine(model, capacity=65):
    engine = engines.Engine(model)
    row, ids = engine.open(capacity), prompt
    for token in BEGINNING + [None]:
        logits = engine.forward([(row, ids)])[0]
        ids = [token]
    return logits


def repeated(self, layer_index, q, k, v):
    """The engine's cached attention, but with repeated KV heads as in generate()."""
    pool = self.pools[layer_index]
    rows, positions = self.where
    pool[:, rows, :, positions] = self._real(torch.stack((k, v), 2).permute(0, 3, 2, 1, 4))
    keys, values = pool[(slice(None), *self.view)]
    return F.scaled_dot_product_attention(q, repeat_kv(keys, self.copies), repeat_kv(values, self.copies))


exact = copy.deepcopy(model).double()
single = torch.Tensor.float
torch.Tensor.float = torch.Tensor.double  # RMSNorm asks for float32 by name.
show("float64, generate()", run(exact, prompt, 18)[1][-1])
show("float64, engine, one chat", in_engine(exact))
torch.Tensor.float = single
plain = run(model, prompt, 18)[1][-1]
show("float32, generate()", plain)
show("float32, engine, one chat", in_engine(model))
show("float32, engine, one chat, capacity 128", in_engine(model, 128))
original = engines.CachedPass.attend
engines.CachedPass.attend = repeated
swapped = in_engine(model)
show("float32, engine, one chat, KV heads repeated as generate()", swapped)
print("   same bits as generate():", torch.equal(swapped, plain))
engines.CachedPass.attend = original

# The same numbers in, one row alone and as row 2 of a batch: do single operations give the same bits?
torch.manual_seed(0)
for count in (1, 2, 3, 4, 8, 16):
    x = torch.randn(count, 1, 64)
    layer = model.model.layers[0]
    with torch.inference_mode():
        print(f"rows={count:2} same bits as alone:", {
            name: all(torch.equal(f(x)[n], f(x[n:n + 1])[0]) for n in range(count)) for name, f in {
                "q_proj": layer.self_attn.q_proj, "o_proj": layer.self_attn.o_proj, "down_proj": lambda x: layer.mlp.down_proj(x.repeat(1, 1, 2)),
                "head": lambda x: F.linear(x[:, 0], model.model.embed_tokens.weight), "silu": F.silu,
                "norm": layer.input_layernorm}.items()})
q, k, v = torch.randn(1, 4, 1, 16), torch.randn(1, 2, 30, 16), torch.randn(1, 2, 30, 16)
one = F.scaled_dot_product_attention(q, repeat_kv(k, 2), repeat_kv(v, 2))
two = F.scaled_dot_product_attention(q.reshape(1, 2, 2, 16), k, v).reshape(q.shape)
print("attention with shared against repeated KV heads: same bits", torch.equal(one, two),
      f"largest difference {(one - two).abs().max().item():.3e}")
