"""Save Hugging Face's own greedy replies as a small fixture. Run once, by hand:

    python tests/make_hf_fixture.py

Loads the Hugging Face model in float32 (about 2 GB). The tests read only the JSON.
Do not rerun this to make a failing test pass.
"""
import json
import sys
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from secondwind.download_model import MODEL_ID, REVISION
from secondwind.weights import model_dir

FIXTURE = Path(__file__).with_name("hf_greedy.json")
NEW_TOKENS = 50
TOP = 5

SHORT = "The capital of France is"

CODE = '''def fibonacci(n):
    """Return the nth Fibonacci number."""
    if n < 2:
        return n
    return fibonacci(n - 1) + fibonacci(n - 2)


def factorial(n):
'''

LIGHTHOUSE = """The lighthouse at Marrow Point was built in 1871, after three ships were lost on the same reef in one winter. The first keeper, a retired sailor named Tobias Venn, lived there with his sister and two goats. Every evening he climbed one hundred and twelve steps, trimmed the wick, wound the clockwork that turned the lens, and wrote a line in the logbook. Most lines were short: the wind, the sea, the number of sails he had counted. Some were longer. In the spring of 1874 he described a fog so thick that he rang the bell by hand for thirty hours, sleeping between strokes, because the machine that should have rung it had rusted through.

The logbooks survived, and that is why the town still argues about the night of the ninth of October. According to the official report, the lamp was out for almost an hour and a cargo boat struck the reef. According to the logbook, the lamp never went out at all. A historian who compared the two accounts noticed something that everyone else had missed. The entry for the ninth was written in a different ink, and the handwriting was not the keeper's. She concluded that"""

HARBOUR = """Notes for the new harbour scheduling system

The harbour has four berths. Two of them can take ships of any length, one is limited to ships under ninety metres, and the last is used only for the ferry. Until now the schedule has been kept on a whiteboard in the control room, and the rules for changing it have lived in the heads of the three people who work there. This document writes those rules down so that a program can follow them.

First, the ferry always wins. It arrives six times a day, and if it is late every other movement waits. Second, a ship that carries fresh food goes ahead of a ship that does not, unless the second ship has already been waiting for more than twelve hours. Third, no ship may enter or leave when the wind is above forty knots. When the wind drops, the queue starts again in its old order, and nobody loses their place because of the weather. Fourth, a berth must stay empty for thirty minutes after a tanker leaves, so that the crew can check the water for oil.

These rules sound simple, but they interact. Suppose a tanker leaves the long berth at ten o'clock, the ferry is due at a quarter past ten, and a fruit ship has been waiting since dawn. The long berth is not free until half past ten. The short berth is free, but the fruit ship is one hundred and ten metres long. The controller has to let the ferry in first, then the fruit ship, and must tell the fruit ship about the delay early enough that it does not start its engines for nothing. In practice the controllers solve this by looking twenty minutes ahead and writing a small plan in the corner of the whiteboard.

The program should do the same. Every five minutes it reads the wind speed, the list of waiting ships and the state of each berth. It then produces a plan for the next hour and shows what changed since the last plan. A controller can accept the plan, or move one ship by hand. When a ship is moved by hand, the program must keep that choice and plan around it, even if the result is slower. People will not trust a system that quietly undoes their decisions.

There is one more requirement, and it is the one the staff care about most. If the program stops for any reason, the last accepted plan must still be on the screen, with the time it was made. A stale plan with a clear label is useful. A blank screen is not. When the program starts again, it must read back every decision made before the failure, in order, and it must not announce any movement twice, because the captains act on each announcement as soon as they hear it.

To test this, we will replay the records from last summer. For each day, the program receives the same arrivals and the same weather, and we compare its plan with what the controllers actually did. We expect three kinds of difference:

1."""


def main():
    path = model_dir()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, attn_implementation="eager", local_files_only=True).eval()
    cases = []
    for name, prompt in (("short", SHORT), ("code", CODE), ("lighthouse", LIGHTHOUSE), ("harbour", HARBOUR)):
        ids = tokenizer(prompt, return_tensors="pt").input_ids
        with torch.inference_mode():
            # eos_token_id=None: always produce the full length, even past an end-of-text token.
            result = model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                    max_new_tokens=NEW_TOKENS, eos_token_id=None, pad_token_id=0,
                                    output_logits=True, return_dict_in_generate=True)
        top = torch.cat(result.logits).float().topk(TOP)
        output = result.sequences[0, ids.shape[1]:].tolist()
        assert len(output) == NEW_TOKENS and output == top.indices[:, 0].tolist()
        gap = (top.values[:, 0] - top.values[:, 1]).min().item()
        print(f"{name}: {ids.shape[1]} prompt tokens, {len(set(output))} distinct, smallest top-2 gap {gap:.4f}")
        print("   ", repr(tokenizer.decode(output)))
        cases.append({"name": name, "prompt_ids": ids[0].tolist(), "output_ids": output,
                      "top_ids": top.indices.tolist(), "top_logits": top.values.tolist()})
    record = {"model": MODEL_ID, "revision": REVISION, "dtype": "float32", "attention": "eager",
              "torch": torch.__version__, "transformers": transformers.__version__, "cases": cases}
    # One case per line keeps the file small and diffs readable.
    body = ",\n".join(json.dumps(case) for case in cases)
    header = json.dumps({key: value for key, value in record.items() if key != "cases"})
    FIXTURE.write_text(f'{header[:-1]}, "cases": [\n{body}\n]}}\n', encoding="utf-8")
    print(f"Wrote {FIXTURE} ({FIXTURE.stat().st_size / 1000:.0f} kB)")


if __name__ == "__main__":
    main()
