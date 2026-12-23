"""Compare our greedy replies with Hugging Face's, for sizes that have no saved fixture.

    python bench/hf_match.py --device cuda --size 1.5B --output results/hf.json
"""
import argparse

import torch
import transformers

from common import add_common_arguments, describe, fixture_cases, save, weights_dir
from resume_check import NEW_TOKENS, run, top2_gap
from secondwind.weights import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser)
    args = parser.parse_args()
    dtype, path = getattr(torch, args.dtype), weights_dir(args)
    prompts = {case["name"]: case["prompt_ids"] for case in fixture_cases()}
    theirs = {}
    model = transformers.AutoModelForCausalLM.from_pretrained(path, dtype=dtype, local_files_only=True)
    model = model.to(args.device).eval()
    for name, prompt in prompts.items():
        ids = torch.tensor([prompt], device=args.device)
        with torch.inference_mode():
            reply = model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                   max_new_tokens=NEW_TOKENS, eos_token_id=None, pad_token_id=0,
                                   output_logits=True, return_dict_in_generate=True)
        theirs[name] = reply.sequences[0, len(prompt):].tolist(), torch.cat(reply.logits).float().cpu()
    del model, reply
    if args.device != "cpu":
        torch.cuda.empty_cache()
    model, rows = load_model(path, device=args.device, dtype=dtype), []
    for name, prompt in prompts.items():
        tokens, logits = run(model, prompt, NEW_TOKENS)
        expected, expected_logits = theirs[name]
        at = next((i for i, pair in enumerate(zip(tokens, expected)) if pair[0] != pair[1]), None)
        same = NEW_TOKENS if at is None else at + 1  # Up to the first difference the inputs were equal.
        error = (torch.stack(logits)[:same] - expected_logits[:same]).abs().max().item()
        rows.append({"case": name, "changed_at": at, "max_logit_error": error,
                     "top2_gap": None if at is None else top2_gap(expected_logits[at])})
        print(rows[-1], flush=True)
    save({**describe(args), "transformers": transformers.__version__, "new_tokens": NEW_TOKENS, "cases": rows,
          "complete": True}, args.output)
    raise SystemExit(any(row["changed_at"] is not None for row in rows))


if __name__ == "__main__":
    main()
