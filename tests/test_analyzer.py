"""Unit tests for analyzers in Annif"""

import time
from unittest import mock

import pytest

import annif.analyzer

_TEXT = (
    "But I must explain to you how all this mistaken idea of "
    "denouncing pleasure and praising pain was born and I will give you a "
    "complete account of the system, and expound the actual teachings of the "
    "great explorer of the truth, the master-builder of human happiness. No "
    "one rejects, dislikes, or avoids pleasure itself, because it is "
    "pleasure, but because those who do not know how to pursue pleasure "
    "rationally encounter consequences that are extremely painful. Nor again "
    "is there anyone who loves or pursues or desires to obtain pain of "
    "itself, because it is pain, but because occasionally circumstances occur "
    "in which toil and pain can procure him some great pleasure. To take a "
    "trivial example, which of us ever undertakes laborious physical "
    "exercise, except to obtain some advantage from it? But who has any right "
    "to find fault with a man who chooses to enjoy a pleasure that has no "
    "annoying consequences, or one who avoids a pain that produces no "
    "resultant pleasure?"
)

_WORD_TOKENIZE_RATIO_LIMIT = 250
_SENT_TOKENIZE_RATIO_LIMIT = 30


def _best_call_time_us(func, iterations=100, rounds=5) -> float:
    """Measure the best-observed mean CPU time in microseconds of a
    single call to func. Using time.thread_time() and keeping the best
    of several rounds minimizes the effect of machine speed and noise."""
    func()
    best = float("inf")
    for _ in range(rounds):
        start = time.thread_time()
        for _ in range(iterations):
            func()
        elapsed_us = (time.thread_time() - start) / iterations * 1e6
        best = min(best, elapsed_us)
    return best


def test_get_analyzer_nonexistent():
    with pytest.raises(ValueError):
        annif.analyzer.get_analyzer("nonexistent")


def test_get_analyzer_badspec():
    with pytest.raises(ValueError):
        annif.analyzer.get_analyzer("()")


@mock.patch("nltk.data.find", side_effect=LookupError("Resource punkt_tab not found"))
@mock.patch("nltk.download")
def test_nltk_data_missing(download, find):
    annif.analyzer.get_analyzer("snowball(english)")
    assert find.called
    assert download.called
    assert download.call_args == mock.call("punkt_tab")


def test_english_analyzer_normalize_word():
    analyzer = annif.analyzer.get_analyzer("snowball(english)")
    assert analyzer._normalize_word("running") == "run"
    assert analyzer._normalize_word("words") == "word"


def test_english_tokenize_sentences():
    analyzer = annif.analyzer.get_analyzer("snowball(english)")
    sentences = analyzer.tokenize_sentences(_TEXT)
    assert len(sentences) == 5


def test_english_tokenize_words():
    analyzer = annif.analyzer.get_analyzer("snowball(english)")
    text = """To take a trivial example, which of us ever undertakes
    laborious physical exercise, except to obtain some advantage from it?"""
    words = analyzer.tokenize_words(text)
    assert len(words) == 14


def test_english_tokenize_words_no_filter():
    analyzer = annif.analyzer.get_analyzer("snowball(english)")
    text = """To take a trivial example, which of us ever undertakes
    laborious physical exercise, except to obtain some advantage from it?"""
    words = analyzer.tokenize_words(text, filter=False)
    assert len(words) == 23


def test_english_filter_words_min_token():
    analyzer = annif.analyzer.get_analyzer("snowball(english,token_min_length=2)")
    text = """Since 2000, a 3D printer can be used to print
    3 kinds of objects."""
    words = analyzer.tokenize_words(text)
    assert len(words) == 11
    assert "2000" not in words
    assert "sinc" in words
    assert "object" in words
    assert "a" not in words


def test_swedish_analyzer_normalize_word():
    analyzer = annif.analyzer.get_analyzer("snowball(swedish)")
    assert analyzer._normalize_word("gamla") == "gaml"
    assert analyzer._normalize_word("hundar") == "hund"


def test_snowball_finnish_analyzer_normalize_word():
    analyzer = annif.analyzer.get_analyzer("snowball(finnish)")
    assert analyzer._normalize_word("vanhat") == "vanh"
    assert analyzer._normalize_word("koirien") == "koir"


def test_simple_analyzer():
    analyzer = annif.analyzer.get_analyzer("simple")
    assert analyzer._normalize_word("Big") == "big"


def test_simple_analyzer_token_size():
    analyzer = annif.analyzer.get_analyzer("simple(token_min_length=2)")
    text = "I do stuff"
    tokens = analyzer.tokenize_words(text)
    assert len(tokens) == 2


def test_nltk_tokenize_words_performance():
    """Guard against the nltk tokenizer performance regression by measuring
    the cost of tokenize_words relative to str.split, which cancels out
    machine speed differences between local and CI environments."""
    analyzer = annif.analyzer.get_analyzer("snowball(english)")

    reference_us = _best_call_time_us(lambda: _TEXT.split())
    word_us = _best_call_time_us(lambda: analyzer.tokenize_words(_TEXT))

    assert word_us / reference_us < _WORD_TOKENIZE_RATIO_LIMIT, (
        f"tokenize_words took {word_us:.0f} µs, "
        f"{word_us / reference_us:.0f}x the str.split reference of "
        f"{reference_us:.0f} µs"
    )


def test_nltk_tokenize_sentences_performance():
    """Guard against the nltk tokenizer performance regression by measuring
    the cost of tokenize_sentences relative to str.split, which cancels out
    machine speed differences between local and CI environments."""
    analyzer = annif.analyzer.get_analyzer("snowball(english)")

    reference_us = _best_call_time_us(lambda: _TEXT.split())
    sentence_us = _best_call_time_us(lambda: analyzer.tokenize_sentences(_TEXT))

    assert sentence_us / reference_us < _SENT_TOKENIZE_RATIO_LIMIT, (
        f"tokenize_sentences took {sentence_us:.0f} µs, "
        f"{sentence_us / reference_us:.0f}x the str.split reference of "
        f"{reference_us:.0f} µs"
    )
