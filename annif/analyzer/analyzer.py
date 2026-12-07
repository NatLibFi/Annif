"""Common functionality for analyzers."""

from __future__ import annotations

import abc
import functools
import unicodedata
from collections.abc import Iterator

import annif

logger = annif.logger

_KEY_TOKEN_MIN_LENGTH = "token_min_length"
_NLTK_TOKENIZER_DATA = "punkt_tab"
_SENTENCE_CHUNK_CHARS = 50_000


class Analyzer(metaclass=abc.ABCMeta):
    """Base class for language-specific analyzers. Either tokenize_words or
    _normalize_word must be overridden in subclasses. Other methods may be
    overridden when necessary."""

    name = None
    token_min_length = 3  # default value, can be overridden in instances

    @staticmethod
    def is_available() -> bool:
        """Return True if the analyzer is available for use, False if not."""
        return True  # can be overridden in implementations if necessary

    def __init__(self, **kwargs) -> None:
        if _KEY_TOKEN_MIN_LENGTH in kwargs:
            self.token_min_length = int(kwargs[_KEY_TOKEN_MIN_LENGTH])

        import nltk.data

        try:
            nltk.data.find("tokenizers/" + _NLTK_TOKENIZER_DATA)
        except LookupError as err:
            logger.debug(str(err))
            if _NLTK_TOKENIZER_DATA in str(err):
                logger.warning(
                    f'NLTK datapackage "{_NLTK_TOKENIZER_DATA}" not found, '
                    "downloading it now."
                )
                nltk.download(_NLTK_TOKENIZER_DATA)
            else:
                raise

    def tokenize_sentences(self, text: str) -> list[str]:
        """Tokenize a piece of text (e.g. a document) into sentences.

        The text is tokenized as a whole. If NLTK's regex time limit
        (nltk.redos, 5 s by default) aborts the run on pathological text,
        the text is retried in chunks of at most _SENTENCE_CHUNK_CHARS
        characters (split at paragraph, then word boundaries) so that
        each individual regex run stays well under the limit.
        """
        import nltk.tokenize

        try:
            return nltk.tokenize.sent_tokenize(text)
        except TimeoutError:
            logger.warning(
                "sent_tokenize of %d-char text exceeded the NLTK regex "
                "time limit; retrying in chunks of %d chars",
                len(text),
                _SENTENCE_CHUNK_CHARS,
            )
            return [
                sentence
                for chunk in self._iter_sentence_chunks(text, _SENTENCE_CHUNK_CHARS)
                for sentence in nltk.tokenize.sent_tokenize(chunk)
            ]

    @classmethod
    def _iter_sentence_chunks(
        cls, text: str, max_chars: int = _SENTENCE_CHUNK_CHARS
    ) -> Iterator[str]:
        """Split text into paragraphs, further splitting over-long
        paragraphs on whitespace, so that no chunk exceeds max_chars."""
        for line in text.splitlines():
            if not line.strip():
                continue
            if len(line) <= max_chars:
                yield line
                continue
            buf = ""
            for word in line.split():
                if buf and len(buf) + 1 + len(word) > max_chars:
                    yield buf
                    buf = word
                else:
                    buf = f"{buf} {word}".strip()
            if buf:
                yield buf

    @functools.lru_cache(maxsize=50000)
    def is_valid_token(self, word: str) -> bool:
        """Return True if the word is an acceptable token."""
        if len(word) < self.token_min_length:
            return False
        for char in word:
            category = unicodedata.category(char)
            if category[0] == "L":  # letter
                return True
        return False

    def tokenize_words(self, text: str, filter: bool = True) -> list[str]:
        """Tokenize a piece of text (e.g. a sentence) into words. If
        filter=True (default), only return valid tokens (e.g. not
        punctuation, numbers or very short words)"""

        import nltk.tokenize

        return [
            self._normalize_word(word)
            for word in nltk.tokenize.word_tokenize(text)
            if (not filter or self.is_valid_token(word))
        ]

    def _normalize_word(self, word):
        """Normalize (stem or lemmatize) a word form into a normal form."""
        pass  # pragma: no cover
