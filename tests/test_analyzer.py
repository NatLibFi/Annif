"""Unit tests for analyzers in Annif"""

from unittest import mock

import pytest

import annif.analyzer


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

    text = """But I must explain to you how all this mistaken idea of
    denouncing pleasure and praising pain was born and I will give you a
    complete account of the system, and expound the actual teachings of the
    great explorer of the truth, the master-builder of human happiness. No
    one rejects, dislikes, or avoids pleasure itself, because it is
    pleasure, but because those who do not know how to pursue pleasure
    rationally encounter consequences that are extremely painful. Nor again
    is there anyone who loves or pursues or desires to obtain pain of
    itself, because it is pain, but because occasionally circumstances occur
    in which toil and pain can procure him some great pleasure. To take a
    trivial example, which of us ever undertakes laborious physical
    exercise, except to obtain some advantage from it? But who has any right
    to find fault with a man who chooses to enjoy a pleasure that has no
    annoying consequences, or one who avoids a pain that produces no
    resultant pleasure?"""

    sentences = analyzer.tokenize_sentences(text)
    assert len(sentences) == 5


def test_tokenize_sentences_chunking_on_timeout(monkeypatch):
    """If sent_tokenize raises TimeoutError (NLTK's regex time limit),
    tokenize_sentences must retry in chunks (split at paragraph/word
    boundaries) instead of propagating the error."""
    import nltk.tokenize

    import annif.analyzer.analyzer as analyzer_mod

    analyzer = annif.analyzer.get_analyzer("snowball(english)")
    monkeypatch.setattr(analyzer_mod, "_SENTENCE_CHUNK_CHARS", 200)

    calls = []

    def fake_sent_tokenize(text):
        calls.append(text)
        if len(text) > 200:
            raise TimeoutError("simulated NLTK regex time limit")
        return ["sentence of the chunk"]

    monkeypatch.setattr(nltk.tokenize, "sent_tokenize", fake_sent_tokenize)

    text = "word " * 100  # one long "paragraph" of 500 chars
    sentences = analyzer.tokenize_sentences(text)

    # first call on the whole text (which failed), then one per chunk
    assert len(calls[0]) > 200
    assert all(len(chunk) <= 200 for chunk in calls[1:])
    # all chunks' sentences are returned
    assert sentences == ["sentence of the chunk"] * (len(calls) - 1)
    # no content lost: chunks cover the whole text
    assert " ".join(" ".join(calls[1:]).split()) == text.strip()


def test_tokenize_sentences_no_timeout_no_chunking(monkeypatch):
    """With the normal (generous) timeout, tokenize_sentences must return
    exactly what sent_tokenize returns - no chunking on the fast path."""
    import nltk.tokenize

    analyzer = annif.analyzer.get_analyzer("snowball(english)")

    text = "One sentence. Two sentences. A third?"
    expected = nltk.tokenize.sent_tokenize(text)
    assert analyzer.tokenize_sentences(text) == expected


def test_iter_sentence_chunks_respects_max_chars():
    """_iter_sentence_chunks must not yield chunks over max_chars, must
    split at word boundaries, and must skip empty lines."""
    import annif.analyzer.analyzer as analyzer_mod

    max_chars = 20
    words = [f"word{i}" for i in range(100)]
    text = "first line\n\n" + " ".join(words)
    chunks = list(analyzer_mod.Analyzer._iter_sentence_chunks(text, max_chars))
    assert all(len(chunk) <= max_chars for chunk in chunks)
    # all words preserved, order intact, no fragments
    assert " ".join(chunks).split() == ("first line " + " ".join(words)).split()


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
