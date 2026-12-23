"""Fixtures for the real-model tests. Weights and replies are loaded once per run."""
import json
from pathlib import Path

import pytest
import torch

from resume_check import NEW_TOKENS, run
from secondwind.weights import load_model

# oneDNN spends about 10x longer on one-token steps on ARM CPUs, probably repacking the
# weight matrices on every call. Plain PyTorch kernels give the same tokens.
torch.backends.mkldnn.set_flags(False)
torch.set_num_threads(min(4, torch.get_num_threads()))

HF = json.loads(Path(__file__).with_name("hf_greedy.json").read_text(encoding="utf-8"))


def pytest_generate_tests(metafunc):
    if "case" in metafunc.fixturenames:
        metafunc.parametrize("case", HF["cases"], ids=[case["name"] for case in HF["cases"]], scope="session")


@pytest.fixture(scope="session")
def real_model():
    return load_model()


@pytest.fixture(scope="session")
def real_replies(real_model):
    """Uninterrupted cached replies by case name, computed on first use."""
    replies = {}

    def get(case):
        if case["name"] not in replies:
            replies[case["name"]] = run(real_model, case["prompt_ids"], NEW_TOKENS)
        return replies[case["name"]]
    return get
