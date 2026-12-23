"""Our cached greedy replies against replies saved from Hugging Face."""
import pytest
import torch

from conftest import HF
from resume_check import NEW_TOKENS, top2_gap
from secondwind.download_model import MODEL_ID, REVISION

TOLERANCE = 1e-3


def test_fixture_is_complete():
    assert (HF["model"], HF["revision"], HF["dtype"]) == (MODEL_ID, REVISION, "float32")
    lengths = [len(case["prompt_ids"]) for case in HF["cases"]]
    assert len(set(lengths)) == 4 and min(lengths) < 10 and max(lengths) > 500
    for case in HF["cases"]:
        assert len(case["output_ids"]) == len(case["top_ids"]) == len(case["top_logits"]) == NEW_TOKENS


@pytest.mark.real_weights
def test_cached_reply_matches_hugging_face(real_replies, case):
    tokens, logits = real_replies(case)
    for step, (ours, theirs) in enumerate(zip(tokens, case["output_ids"], strict=True)):
        hf_gap = case["top_logits"][step][0] - case["top_logits"][step][1]
        assert ours == theirs, f"step {step}: top-2 gap ours={top2_gap(logits[step]):.6g}, HF={hf_gap:.6g}"
    ours = torch.stack(logits).gather(1, torch.tensor(case["top_ids"]))
    error = (ours - torch.tensor(case["top_logits"])).abs().max().item()
    print(f"{case['name']}: {len(tokens)} tokens equal, max top-5 logit error {error:.3g}")
    assert error < TOLERANCE
