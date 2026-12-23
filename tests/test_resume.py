"""The real model resumes a reply from tokens alone, without losing or repeating any."""
import pytest

from resume_check import SPLITS, assert_resume_matches


@pytest.mark.real_weights
@pytest.mark.parametrize("k", SPLITS)
def test_resume_matches_uninterrupted(real_model, real_replies, case, k):
    assert_resume_matches(real_model, case["prompt_ids"], real_replies(case), k)
