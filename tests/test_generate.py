"""Greedy loop checks on the tiny model."""
import pytest
import torch

from resume_check import NEW_TOKENS, SPLITS, assert_resume_matches, run
from secondwind.generate import generate
from tiny import make_tiny_model

PROMPT = [3, 1, 4, 1, 5, 9, 2, 6]


@pytest.fixture(scope="module")
def model():
    model = make_tiny_model(hidden_size=64, intermediate_size=128, num_attention_heads=4,
                            num_key_value_heads=2, vocab_size=256, max_position_embeddings=128)
    # At their default scale the random layers barely matter and the tied output head
    # echoes one token. Larger projections give a varied reply that depends on context.
    for name, parameter in model.named_parameters():
        if "_proj" in name:
            parameter.data.mul_(4)
    return model


@pytest.fixture(scope="module")
def reference(model):
    return run(model, PROMPT, NEW_TOKENS)


def test_cached_tokens_match_full_recomputation(model, reference):
    ids = list(PROMPT)
    with torch.inference_mode():
        for token in reference[0]:
            assert int(model(torch.tensor([ids]))[0, -1].argmax()) == token
            ids.append(token)


def test_reference_reply_is_varied(reference):
    # A reply stuck on one token would let the resume test pass for free.
    assert len(set(reference[0])) >= 10


@pytest.mark.parametrize("k", SPLITS)
def test_resume_matches_uninterrupted(model, reference, k):
    assert_resume_matches(model, PROMPT, reference, k)


def test_resume_check_catches_a_wrong_token(model, reference):
    tokens, logits = reference
    broken = tokens[:-1] + [(tokens[-1] + 1) % 256]
    with pytest.raises(AssertionError, match="position 49.*top-2 logit gap"):
        assert_resume_matches(model, PROMPT, (broken, logits), 7)


def test_stop_token_is_yielded_then_generation_ends(model, reference):
    stop = reference[0][5]
    expected = reference[0][:reference[0].index(stop) + 1]
    assert [token for token, _ in generate(model, PROMPT, NEW_TOKENS, stop_id=stop)] == expected


def test_reply_can_fill_the_context_exactly(model):
    # 128 positions hold the prompt plus all but the last new token.
    assert len(list(generate(model, [1] * 120, 9))) == 9
    with pytest.raises(ValueError, match="context length"):
        next(generate(model, [1] * 120, 10))


def test_invalid_requests_are_rejected(model):
    with pytest.raises(ValueError, match="max_new_tokens"):
        next(generate(model, PROMPT, 0))
    with pytest.raises(ValueError, match="nonempty"):
        next(generate(model, [], 3))
