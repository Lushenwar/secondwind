"""Contract tests against the pinned local fast tokenizer, without a model."""
import random

import pytest
from tokenizers import Tokenizer

from secondwind.detokenizer import IncrementalDecoder, _BYTE_LEVEL_INVERSE
from secondwind.weights import model_dir

pytestmark = pytest.mark.real_weights  # Needs the tokenizer file, not the model.


@pytest.fixture(scope="module")
def tokenizer():
    return Tokenizer.from_file(str(model_dir() / "tokenizer.json"))


EOS = 151643


def special_ids(tokenizer):
    return [i for i, token in tokenizer.get_added_tokens_decoder().items() if token.special]


def byte_ids(tokenizer, data):
    alphabet = {value: char for char, value in _BYTE_LEVEL_INVERSE.items()}
    return [tokenizer.token_to_id(alphabet[byte]) for byte in data]


def assert_stream_matches(tokenizer, ids):
    decoder = IncrementalDecoder(tokenizer)
    pieces = [decoder.push(token_id) for token_id in ids]
    pieces.append(decoder.finish())
    expected = tokenizer.decode(ids, skip_special_tokens=True)
    assert "".join(pieces) == expected
    return pieces


@pytest.mark.parametrize("text", ["hello, world!", "  leading\nnew line", "你好 café 😀", "a  . don't"])
def test_encoded_text(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    assert "".join(assert_stream_matches(tokenizer, ids)) == text


def test_partial_multibyte_and_special_tokens(tokenizer):
    ids = byte_ids(tokenizer, "😀".encode("utf-8"))
    decoder = IncrementalDecoder(tokenizer)
    assert decoder.push(ids[0]) == ""
    assert decoder.push(EOS) == ""
    assert decoder.push(ids[1]) == ""
    assert decoder.push(ids[2]) == ""
    assert decoder.push(ids[3]) == "😀"
    assert decoder.finish() == ""
    assert_stream_matches(tokenizer, [ids[0], EOS, *ids[1:]])


@pytest.mark.parametrize("data", [b"\xf0", b"\xf0\x9f", b"\xe4\xbd", b"\x80", b"\xf0A", b"\xed\xa0\x80", b"\xe2\x82A", b"\xff\xff"])
def test_incomplete_and_invalid_utf8(tokenizer, data):
    assert_stream_matches(tokenizer, byte_ids(tokenizer, data))


def test_terminal_flush_and_lifecycle(tokenizer):
    decoder = IncrementalDecoder(tokenizer)
    assert decoder.push(byte_ids(tokenizer, b"\xf0")[0]) == ""
    assert decoder.finish() == "\ufffd"
    assert decoder.finish() == ""
    with pytest.raises(RuntimeError, match="after finish"):
        decoder.push(0)
    assert_stream_matches(tokenizer, [])


def test_all_special_and_added_tokens(tokenizer):
    for token_id in special_ids(tokenizer):
        assert_stream_matches(tokenizer, [token_id])
    for token_id, added in tokenizer.get_added_tokens_decoder().items():
        if not added.special:
            assert "".join(assert_stream_matches(tokenizer, [token_id])) == added.content
    assert_stream_matches(tokenizer, [151657, EOS, 151658])


def test_missing_and_invalid_ids(tokenizer):
    assert_stream_matches(tokenizer, [tokenizer.get_vocab_size() + 100])
    decoder = IncrementalDecoder(tokenizer)
    with pytest.raises(ValueError):
        decoder.push(-1)
    with pytest.raises(TypeError):
        decoder.push(1.5)


def test_seeded_arbitrary_byte_streams(tokenizer):
    rng = random.Random(8741)
    specials = special_ids(tokenizer)
    for _ in range(1000):
        raw = bytes(rng.randrange(256) for _ in range(rng.randrange(0, 50)))
        ids = byte_ids(tokenizer, raw)
        if ids and rng.randrange(2):
            ids.insert(rng.randrange(len(ids) + 1), rng.choice(specials))
        assert_stream_matches(tokenizer, ids)


def test_seeded_arbitrary_vocabulary_streams(tokenizer):
    rng = random.Random(692)
    vocabulary_size = tokenizer.get_vocab_size()
    for _ in range(1000):
        ids = [rng.randrange(vocabulary_size) for _ in range(rng.randrange(0, 30))]
        assert_stream_matches(tokenizer, ids)


def test_all_vocabulary_entries_are_byte_level(tokenizer):
    # Detect incompatibility if a different tokenizer or its added tokens are used.
    specials = set(special_ids(tokenizer))
    for token, token_id in tokenizer.get_vocab().items():
        if token_id not in specials:
            assert all(char in _BYTE_LEVEL_INVERSE for char in token), (token_id, token)
