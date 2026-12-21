"""Backend that returns most similar subjects based on similarity in sparse
TF-IDF normalized bag-of-words vector space"""

from __future__ import annotations

import os.path
import tempfile
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.sparse import csr_array, load_npz, save_npz
from sklearn.preprocessing import normalize

import annif.util
from annif.exception import (
    NotInitializedException,
    NotSupportedException,
    OperationFailedException,
)
from annif.suggestion import SuggestionBatch

from . import backend, mixins

if TYPE_CHECKING:
    from collections.abc import Iterator

    from annif.corpus import Document, DocumentCorpus


class SubjectBuffer:
    """A file-backed buffer to store and retrieve subject text."""

    BUFFER_SIZE = 100

    def __init__(self, tempdir: str, subject_id: int) -> None:
        filename = "{:08d}.txt".format(subject_id)
        self._path = os.path.join(tempdir, filename)
        self._buffer = []
        self._created = False

    def flush(self) -> None:
        if self._created:
            mode = "a"
        else:
            mode = "w"

        with open(self._path, mode, encoding="utf-8") as subjfile:
            for text in self._buffer:
                print(text, file=subjfile)

        self._buffer = []
        self._created = True

    def write(self, text: str) -> None:
        self._buffer.append(text)
        if len(self._buffer) >= self.BUFFER_SIZE:
            self.flush()

    def read(self) -> str:
        if not self._created:
            # file was never created - we can simply return the buffer content
            return "\n".join(self._buffer)
        else:
            with open(self._path, "r", encoding="utf-8") as subjfile:
                return subjfile.read() + "\n" + "\n".join(self._buffer)


class TFIDFBackend(mixins.TfidfVectorizerMixin, backend.AnnifBackend):
    """TF-IDF vector space similarity based backend for Annif"""

    name = "tfidf"

    # defaults for uninitialized instances
    _tfidf_matrix = None

    MATRIX_FILE = "tfidf-matrix.npz"
    OLD_INDEX_FILE = "tfidf-index"

    def _generate_subjects_from_documents(
        self, corpus: DocumentCorpus
    ) -> Iterator[str]:
        with tempfile.TemporaryDirectory() as tempdir:
            subject_buffer = {}
            for subject_id in range(len(self.project.subjects)):
                subject_buffer[subject_id] = SubjectBuffer(tempdir, subject_id)

            for doc in corpus.documents:
                tokens = self.project.analyzer.tokenize_words(doc.text)
                for subject_id in doc.subject_set:
                    subject_buffer[subject_id].write(" ".join(tokens))

            for sid in range(len(self.project.subjects)):
                yield subject_buffer[sid].read()

    def _initialize_index(self) -> None:
        if self._tfidf_matrix is None:
            path = os.path.join(self.datadir, self.MATRIX_FILE)
            self.debug("loading tf-idf matrix from {}".format(path))
            if os.path.exists(path):
                self._tfidf_matrix = load_npz(path)
            elif os.path.exists(os.path.join(self.datadir, self.OLD_INDEX_FILE)):
                raise OperationFailedException(
                    "TFIDF models trained on Annif versions older than 1.4 cannot be "
                    "loaded. Please retrain your project."
                )
            else:
                raise NotInitializedException(
                    "tf-idf matrix {} not found".format(path),
                    backend_id=self.backend_id,
                )

    def initialize(self, parallel: bool = False) -> None:
        self.initialize_vectorizer()
        self._initialize_index()

    def _train(
        self,
        corpus: DocumentCorpus,
        params: dict[str, Any],
        jobs: int = 0,
    ) -> None:
        if corpus == "cached":
            raise NotSupportedException(
                "Training tfidf project from cached data not supported."
            )
        if corpus.is_empty():
            raise NotSupportedException("Cannot train tfidf project with no documents")
        self.info("transforming subject corpus")
        subjects = self._generate_subjects_from_documents(corpus)
        # Note: Intentionally don't pass a tokenizer to the vectorizer here.
        # Instead the tokenization is done inside _generate_subjects_from_documents
        # and in _suggest_batch. This way, the same train document doesn't have to be
        # tokenized many times during training if it has many subjects.
        self._tfidf_matrix = normalize(self.create_vectorizer(subjects))
        self.info("saving tf-idf matrix")
        annif.util.atomic_save(
            self._tfidf_matrix,
            self.datadir,
            self.MATRIX_FILE,
            lambda obj, filename: save_npz(filename, obj),
        )

    def _suggest_batch(
        self, documents: list[Document], params: dict[str, Any]
    ) -> SuggestionBatch:
        query_vector = normalize(
            self.vectorizer.transform(
                [
                    " ".join(self.project.analyzer.tokenize_words(doc.text))
                    for doc in documents
                ]
            )
        )

        # Compute cosine similarity between query and indexed corpus
        similarities = csr_array(query_vector @ self._tfidf_matrix.T)
        # The matrix has a row for each subject of the vocabulary at training
        # time. Subjects added since then get no score.
        similarities.resize((similarities.shape[0], len(self.project.subjects)))

        self._drop_deprecated_subject_scores(similarities)

        return SuggestionBatch(similarities).filter(int(params["limit"]))

    def _drop_deprecated_subject_scores(self, similarities: csr_array) -> None:
        """Zero out the scores of subjects that are not active anymore, e.g.
        subjects removed from the vocabulary after the model was trained and
        kept as deprecated in their original subject ID slot. Since subject
        IDs are stable across vocabulary updates, a score whose subject ID is
        no longer active must not be suggested."""
        active = np.zeros(len(self.project.subjects), dtype=bool)
        for subject_id, _ in self.project.subjects.active:
            active[subject_id] = True
        keep = active[similarities.indices]
        if not keep.all():
            similarities.data[~keep] = 0.0
            similarities.eliminate_zeros()
