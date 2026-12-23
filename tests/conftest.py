"""Fixtures for the real-model tests. Weights and replies are loaded once per run.

SECONDWIND_TEST_DEVICE=cuda runs the real-model tests on a GPU.
"""
import json
import os
from functools import partial
from pathlib import Path

import pytest

from resume_check import NEW_TOKENS, run
from secondwind.cpu import configure_cpu
from secondwind.shared_weights import shared_weights_dir
from secondwind.weights import load_model, model_dir

configure_cpu()

HF = json.loads(Path(__file__).with_name("hf_greedy.json").read_text(encoding="utf-8"))


DEVICE = os.environ.get("SECONDWIND_TEST_DEVICE", "cpu")


def real_load():
    """How the parent and the workers load the real model, always as float32."""
    # Workers on a CPU share one converted file. A GPU converts its own copy while loading.
    return partial(load_model, shared_weights_dir() if DEVICE == "cpu" else model_dir(), device=DEVICE)


def pytest_generate_tests(metafunc):
    if "case" in metafunc.fixturenames:
        metafunc.parametrize("case", HF["cases"], ids=[case["name"] for case in HF["cases"]], scope="session")


@pytest.fixture(scope="session")
def real_model():
    return real_load()()


@pytest.fixture(scope="session")
def real_replies(real_model):
    """Uninterrupted cached replies by case name, computed on first use."""
    replies = {}

    def get(case):
        if case["name"] not in replies:
            replies[case["name"]] = run(real_model, case["prompt_ids"], NEW_TOKENS)
        return replies[case["name"]]
    return get
