"""Fixtures for the real-model tests. Weights and replies are loaded once per run."""
import json
from pathlib import Path

import pytest

from resume_check import NEW_TOKENS, run
from secondwind.cpu import configure_cpu
from secondwind.weights import load_model

configure_cpu()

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
