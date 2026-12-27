"""Unit tests for the TF-IDF backend in Annif"""

import unittest.mock

import pytest

import annif
import annif.analyzer
import annif.backend
import annif.eval
import annif.vocab
from annif.corpus import Document, DocumentList, SubjectSet
from annif.exception import NotInitializedException, OperationFailedException


def test_tfidf_default_params(project):
    tfidf_type = annif.backend.get_backend("tfidf")
    tfidf = tfidf_type(backend_id="tfidf", config_params={}, project=project)

    expected_default_params = {"limit": 100}  # From AnnifBackend class
    actual_params = tfidf.params
    for param, val in expected_default_params.items():
        assert param in actual_params and actual_params[param] == val


def test_tfidf_train(datadir, document_corpus, project):
    tfidf_type = annif.backend.get_backend("tfidf")
    tfidf = tfidf_type(backend_id="tfidf", config_params={"limit": 10}, project=project)

    tfidf.train(document_corpus)
    assert tfidf._tfidf_matrix.shape[0] > 0
    assert datadir.join("tfidf-matrix.npz").exists()
    assert datadir.join("tfidf-matrix.npz").size() > 0


def test_tfidf_suggest(project):
    tfidf_type = annif.backend.get_backend("tfidf")
    tfidf = tfidf_type(backend_id="tfidf", config_params={"limit": 10}, project=project)

    results = tfidf.suggest(
        [
            Document(
                text="""Arkeologiaa sanotaan joskus myös
        muinaistutkimukseksi tai muinaistieteeksi. Se on humanistinen tiede
        tai oikeammin joukko tieteitä, jotka tutkivat ihmisen menneisyyttä.
        Tutkimusta tehdään analysoimalla muinaisjäännöksiä eli niitä jälkiä,
        joita ihmisten toiminta on jättänyt maaperään tai vesistöjen
        pohjaan."""
            )
        ]
    )[0]

    assert len(results) == 10
    archaeology = project.subjects.by_uri("http://www.yso.fi/onto/yso/p1265")
    assert archaeology in [result.subject_id for result in results]


def test_suggest_params(project):
    tfidf_type = annif.backend.get_backend("tfidf")
    tfidf = tfidf_type(backend_id="tfidf", config_params={"limit": 10}, project=project)
    params = {"limit": 3}

    results = tfidf.suggest(
        [
            Document(
                text="""Arkeologiaa sanotaan joskus myös
        muinaistutkimukseksi tai muinaistieteeksi. Se on humanistinen tiede
        tai oikeammin joukko tieteitä, jotka tutkivat ihmisen menneisyyttä.
        Tutkimusta tehdään analysoimalla muinaisjäännöksiä eli niitä jälkiä,
        joita ihmisten toiminta on jättänyt maaperään tai vesistöjen
        pohjaan."""
            )
        ],
        params,
    )[0]
    assert len(results) == 3


def test_tfidf_suggest_unknown(project):
    tfidf_type = annif.backend.get_backend("tfidf")
    tfidf = tfidf_type(backend_id="tfidf", config_params={"limit": 10}, project=project)

    results = tfidf.suggest([Document(text="abcdefghijk")])[0]  # unknown word

    assert len(results) == 0


def test_tfidf_suggest_old_model_error(datadir, project):
    tfidf_type = annif.backend.get_backend("tfidf")
    tfidf = tfidf_type(backend_id="tfidf", config_params={"limit": 10}, project=project)

    datadir.join("tfidf-matrix.npz").remove()
    datadir.join("tfidf-index").ensure()

    with pytest.raises(OperationFailedException) as excinfo:
        tfidf.suggest([Document(text="abcdefghijk")])

    assert (
        "TFIDF models trained on Annif versions older than 1.4 cannot be loaded"
        in str(excinfo.value)
    )


def test_tfidf_suggest_no_model_error(datadir, project):
    tfidf_type = annif.backend.get_backend("tfidf")
    tfidf = tfidf_type(backend_id="tfidf", config_params={"limit": 10}, project=project)

    datadir.join("tfidf-index").remove()

    with pytest.raises(NotInitializedException) as excinfo:
        tfidf.suggest([Document(text="abcdefghijk")])

    assert f"tf-idf matrix {datadir.join('tfidf-matrix.npz')} not found" in str(
        excinfo.value
    )


def test_tfidf_suggest_after_vocab_update_adds_subjects(tmpdir):
    """A subject added to the vocabulary after training widens the results
    to the current vocabulary, so they can be evaluated against it."""
    subjects = annif.vocab.SubjectIndexFile()
    for letter, label in (("a", "alpha"), ("b", "beta"), ("c", "gamma")):
        subjects.append(
            annif.vocab.Subject(
                uri=f"http://example.org/{letter}",
                labels={"en": label},
                notation=None,
            )
        )
    project = unittest.mock.Mock()
    project.analyzer = annif.analyzer.get_analyzer("simple")
    project.subjects = subjects
    project.datadir = str(tmpdir)
    tfidf_type = annif.backend.get_backend("tfidf")
    tfidf = tfidf_type(backend_id="tfidf", config_params={"limit": 10}, project=project)
    tfidf.train(
        DocumentList(
            [
                Document(
                    text="alpha particles alpha decay", subject_set=SubjectSet([0])
                ),
                Document(
                    text="beta testing beta software", subject_set=SubjectSet([1])
                ),
                Document(text="gamma rays gamma burst", subject_set=SubjectSet([2])),
            ]
        )
    )

    subjects.append(
        annif.vocab.Subject(
            uri="http://example.org/d", labels={"en": "delta"}, notation=None
        )
    )
    tfidf = tfidf_type(backend_id="tfidf", config_params={"limit": 10}, project=project)
    batch = tfidf.suggest([Document(text="gamma burst")])

    assert batch.array.shape == (1, 4)
    assert [s.subject_id for s in batch[0]] == [2]
    eval_batch = annif.eval.EvaluationBatch(subjects)
    eval_batch.evaluate_many(batch, [SubjectSet([2])])
    assert eval_batch.results(metrics=["F1@5"])["F1@5"] == 1.0


def test_tfidf_suggest_after_vocab_update_removes_subject(tmpdir):
    """A subject removed from the vocabulary or excluded after training is not
    suggested and does not use up the limit."""
    vocab = [
        annif.vocab.Subject(
            uri=f"http://example.org/{letter}", labels={"en": label}, notation=None
        )
        for letter, label in (("a", "alpha"), ("b", "beta"), ("c", "gamma"))
    ]
    project = unittest.mock.Mock()
    project.analyzer = annif.analyzer.get_analyzer("simple")
    project.subjects = annif.vocab.SubjectIndexFile()
    for subject in vocab:
        project.subjects.append(subject)
    project.datadir = str(tmpdir)
    tfidf_type = annif.backend.get_backend("tfidf")
    tfidf = tfidf_type(backend_id="tfidf", config_params={"limit": 1}, project=project)
    tfidf.train(
        DocumentList(
            [
                Document(text="alpha particles", subject_set=SubjectSet([0])),
                Document(text="beta testing", subject_set=SubjectSet([1])),
                Document(text="gamma rays", subject_set=SubjectSet([2])),
            ]
        )
    )
    docs = [Document(text="beta testing gamma"), Document(text="beta")]
    assert [s.subject_id for s in tfidf.suggest(docs)[0]] == [1]

    # a subject excluded in the vocabulary settings of the project
    project.subjects = annif.vocab.SubjectIndexFilter(project.subjects, {vocab[1].uri})
    assert [s.subject_id for s in tfidf.suggest(docs)[0]] == [2]

    # a removed subject keeps its place in the vocabulary, but has no labels
    project.subjects = annif.vocab.SubjectIndexFile()
    for subject in (vocab[0], vocab[1]._replace(labels=None), vocab[2]):
        project.subjects.append(subject)
    batch = tfidf.suggest(docs)

    assert batch.array.shape == (2, 3)
    assert [s.subject_id for s in batch[0]] == [2]
    assert batch.array.nnz == 1  # nothing for the second document


def test_tfidf_active_mask_is_cached_until_vocab_changes():
    subjects = annif.vocab.SubjectIndexFile()
    subjects.append(annif.vocab.Subject("http://example.org/a", {"en": "alpha"}, None))
    subjects.append(annif.vocab.Subject("http://example.org/b", None, None))  # removed
    project = unittest.mock.Mock(subjects=subjects)
    tfidf_type = annif.backend.get_backend("tfidf")
    tfidf = tfidf_type(backend_id="tfidf", config_params={}, project=project)

    first = tfidf._active_mask()
    assert first.tolist() == [True, False]
    # repeated calls reuse the cached mask without going through the vocabulary
    assert tfidf._active_mask() is first

    # an added subject or another subject index invalidates the cached mask
    subjects.append(annif.vocab.Subject("http://example.org/c", {"en": "gamma"}, None))
    assert tfidf._active_mask().tolist() == [True, False, True]
    excluded = {"http://example.org/a", "http://example.org/c"}
    project.subjects = annif.vocab.SubjectIndexFilter(subjects, excluded)
    assert tfidf._active_mask().tolist() == [False, False, False]
