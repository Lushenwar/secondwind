"""Rules of the token log, without processes."""
import pytest

from secondwind.protocol import Reply, Token


def make_reply(**kwargs):
    reply = Reply("r", [1, 2], 3, **kwargs)
    reply.next_request()
    return reply


def test_accepts_only_the_next_index_of_the_current_attempt():
    reply = make_reply()
    assert reply.accept(Token("r", 1, 0, 10))
    assert not reply.accept(Token("r", 1, 0, 10))       # repeated
    request = reply.next_request()
    assert (request.attempt, request.logged) == (2, [10])
    assert not reply.accept(Token("r", 1, 1, 99))       # right index, old attempt
    assert not reply.accept(Token("other", 2, 1, 99))   # another reply
    assert reply.accept(Token("r", 2, 1, 11))
    assert reply.tokens == [10, 11]


def test_a_gap_is_an_error_not_a_lost_token():
    with pytest.raises(RuntimeError, match="sent token 1, expected 0"):
        make_reply().accept(Token("r", 1, 1, 10))


def test_complete_at_the_limit_or_stop_token():
    reply = make_reply(stop_id=7)
    reply.accept(Token("r", 1, 0, 5))
    assert not reply.complete
    reply.accept(Token("r", 1, 1, 7))
    assert reply.complete
    with pytest.raises(RuntimeError):
        reply.accept(Token("r", 1, 2, 5))


def test_capacity_leaves_out_the_last_token():
    assert make_reply().capacity == 4  # Two prompt tokens and three new ones; the third is never processed.
