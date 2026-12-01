"""`measure_retrieval_quality.py build` on a scratch database: the A3 kinds.

Synthetic documents only. The lexically unreachable kinds (identifier-split,
typo-1word, typo-2word, phrase-unmatchable) are checked against Postgres itself,
not against the harness's own predicate: the typed query must match their gold
by neither the exact `plainto_tsquery` nor the typo fallback's relaxed tsquery.
The title variants and paraphrases make no such claim.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest
from sqlalchemy import text

from cementic.search import RELAXED_TERM_SHARE, relaxed_tsquery
from tests.integration.pg_helpers import cleanup_pg_tables, seed_active_vector_collection

_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "measure_retrieval_quality_pg", _ROOT / "scripts" / "measure_retrieval_quality.py"
)
assert _spec is not None and _spec.loader is not None
harness = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = harness
_spec.loader.exec_module(harness)

VEC = [1.0, 0.0, 0.0, 0.0]

#: filename -> chunks. Chunks 0-1 are skipped by the two-word and phrase draws.
CORPUS: dict[str, list[str]] = {
    "2021-zorbulating-gradient-quixotic-networks.pdf": [
        "Abstract. We introduce QuixotiNGP, a sampler for volumetric fields.",
        "Pelargonium coefficients govern the sampler. Plasma conduit geometry is fixed.",
        "Further, the plasma conduit geometry constrains growth. "
        "We study the problem of max- imizing the likelihood under noise.",
        "Results follow. Vesicle transport remains slow in every regime we tried.",
    ],
    "2019-attention-based-frog-locomotion-study.pdf": [
        "Abstract. Frogs leap across ponds with remarkable regularity.",
        "Hindlimb tendons store elastic energy during each leap.",
        "We describe a novel eﬃcient locomotion model for amphibian leaping. "
        "Tendon stiffness controls the leap.",
        "Conclusions follow from the tendon stiffness measurements reported above.",
    ],
    "2018-deep-weather-model-calibration.pdf": [
        "Abstract. Barometric calibration of regional weather models.",
        "Isobar spacing varies by region and season.",
        "Calibration of the barometric ensemble uses historical isobar records.",
        "Humidity sensors drift slowly over several seasons of deployment.",
        # Attests the joined `maximizing` outside the document that breaks it.
        "Maximizing forecast skill needs calibrated sensors.",
    ],
    "2020-sparse-coral-reef-recovery-rates.pdf": [
        "Abstract. Coral recovery after bleaching events.",
        "Polyp density rises slowly after bleaching.",
        "Recovery rates depend on reef depth and nutrient availability.",
        "Symbiont transfer between colonies accelerates the recovery.",
    ],
}

NEW_KINDS = "title,identifier-split,typo-1word,typo-2word,phrase-unmatchable,paraphrase,hard"


def _gold_matches(conn, query: str, filename: str) -> bool:
    """Postgres's own answer: does `query` match any chunk of this document."""
    return bool(
        conn.execute(
            text(
                "select exists (select 1 from chunks_v2 c join source_documents d "
                "on d.id = c.document_id where d.source_path like :p "
                "and to_tsvector('english', c.content) @@ plainto_tsquery('english', :q))"
            ),
            {"p": f"%/{filename}", "q": query},
        ).scalar()
    )


#: The kinds whose gold the shipped lexical arm must not be able to return.
UNREACHABLE = ("identifier-split", "typo-1word", "typo-2word", "phrase-unmatchable")


def _arm_reaches(conn, query: str, filename: str) -> tuple[bool, bool]:
    """Postgres's answer, written here and not through the harness.

    (exact, relaxed): whether the document matches `plainto_tsquery`, and the
    relaxed tsquery the typo fallback builds from the query's lexemes with the
    src function it calls.
    """
    lexemes = [
        row[0]
        for row in conn.execute(
            text("select lexeme from unnest(to_tsvector('english', :q))"), {"q": query}
        )
    ]
    tsquery = relaxed_tsquery(lexemes, RELAXED_TERM_SHARE)
    relaxed = False
    if tsquery is not None:
        relaxed = bool(
            conn.execute(
                text(
                    "select exists (select 1 from chunks_v2 c join source_documents d "
                    "on d.id = c.document_id where d.source_path like :p "
                    "and to_tsvector('english', c.content) @@ cast(:t as tsquery))"
                ),
                {"p": f"%/{filename}", "t": tsquery},
            ).scalar()
        )
    return _gold_matches(conn, query, filename), relaxed


@pytest.fixture
def built(pg_engine, pg_session, pg_config, monkeypatch, tmp_path, capsys):
    cleanup_pg_tables(pg_session)
    # The helper makes one revision per call, and a collection may hold only
    # one active revision (uq_pipeline_revisions_one_active). `build` reads
    # chunks_v2 and source_documents by collection, not by revision, so the
    # other documents' revisions can be superseded without hiding them.
    for i, (filename, chunks) in enumerate(CORPUS.items()):
        seed_active_vector_collection(
            pg_session,
            collection="papers",
            source_path=f"/docs/{filename}",
            chunks=[(c, VEC) for c in chunks],
            status="active" if i == 0 else "superseded",
        )
    pg_session.commit()
    monkeypatch.setattr(harness, "get_config", lambda: pg_config)
    monkeypatch.setattr(harness, "get_engine", lambda _url: pg_engine)

    def run(out: Path, seed: int = 11) -> int:
        args = Namespace(collection="papers", n=2, out=str(out), kinds=NEW_KINDS, seed=seed)
        return harness.command_build(args)

    return run, tmp_path, capsys


@pytest.mark.pg
def test_build_emits_every_a3_kind_with_gold_that_fts_cannot_match(built, pg_engine) -> None:
    run, tmp_path, capsys = built
    control = _ROOT / "eval" / "queries.json"
    control_sha = hashlib.sha256(control.read_bytes()).hexdigest() if control.exists() else None

    out = tmp_path / "hard.json"
    assert run(out) == 0
    payload = json.loads(out.read_text())
    queries = [harness.Query(**q) for q in payload["queries"]]
    by_kind: dict[str, list] = {}
    for query in queries:
        by_kind.setdefault(query.kind, []).append(query)

    for kind in (
        "title",
        "identifier-split",
        "typo-1word",
        "typo-2word",
        "phrase-unmatchable",
        "title-dropped",
        "title-reordered",
    ):
        assert by_kind.get(kind), f"no {kind} queries emitted"
    assert "paraphrase" not in by_kind  # loaded from the blind agent's file, not drawn

    quixoti = "2021-zorbulating-gradient-quixotic-networks.pdf"
    frog = "2019-attention-based-frog-locomotion-study.pdf"
    assert [(q.query, q.gold) for q in by_kind["identifier-split"]] == [("quixoti ngp", quixoti)]
    assert {q.gold for q in by_kind["phrase-unmatchable"]} <= {quixoti, frog}
    assert any(
        "maximizing" in q.query and q.gold == quixoti for q in by_kind["phrase-unmatchable"]
    )

    with pg_engine.connect() as conn:
        for kind in UNREACHABLE:
            for query in by_kind.get(kind, []):
                assert _arm_reaches(conn, query.query, query.gold) == (False, False), (kind, query)
        # ... and each is not a trivially empty query either.
        for query in by_kind["typo-2word"]:
            assert len(query.query.split()) == 2
        # Title variants are rule-based edits of the title queries, same gold.
        titles = {q.gold: q.query for q in by_kind["title"]}
        for kind in ("title-dropped", "title-reordered"):
            for query in by_kind[kind]:
                assert query.gold in titles and query.query != titles[query.gold]

    # The paraphrase kind wrote a titles-only file, with no gold in it.
    titles_path, key_path = harness.paraphrase_paths(out)
    titles_blob = titles_path.read_text()
    assert ".pdf" not in titles_blob and "docs" not in titles_blob
    key = json.loads(key_path.read_text())
    assert set(key["gold"].values()) <= set(CORPUS)

    # Report: SHA-256, seed, per-kind counts.
    printed = capsys.readouterr().out
    assert hashlib.sha256(out.read_bytes()).hexdigest() in printed
    assert "seed    11" in printed
    assert "identifier-split: 1" in printed

    # The control file did not move.
    if control_sha is not None:
        assert hashlib.sha256(control.read_bytes()).hexdigest() == control_sha


@pytest.mark.pg
def test_same_seed_same_corpus_gives_the_same_file(built) -> None:
    run, tmp_path, _capsys = built
    assert run(tmp_path / "one.json") == 0
    assert run(tmp_path / "two.json") == 0
    assert (tmp_path / "one.json").read_bytes() == (tmp_path / "two.json").read_bytes()


@pytest.mark.pg
def test_paraphrase_answers_are_added_keyed_to_their_gold(built) -> None:
    run, tmp_path, _capsys = built
    out = tmp_path / "hard.json"
    assert run(out) == 0
    titles_path, key_path = harness.paraphrase_paths(out)
    ids = [i["id"] for i in json.loads(titles_path.read_text())["items"]]
    key = json.loads(key_path.read_text())
    answers = tmp_path / "answers.json"
    item = {"id": ids[0], "paraphrase": "something quite different"}
    answers.write_text(json.dumps({"build_token": key["build_token"], "items": [item]}))
    args = Namespace(queries=str(out), answers=str(answers), titles=None, key=None)
    assert harness.command_paraphrase(args) == 0
    payload = json.loads(out.read_text())
    added = [q for q in payload["queries"] if q["kind"] == "paraphrase"]
    assert added == [
        {
            "query": "something quite different",
            "gold": key["gold"][ids[0]],
            "kind": "paraphrase",
        }
    ]


@pytest.mark.pg
def test_a_phrase_the_relaxed_fallback_would_reach_is_rejected(built, pg_engine) -> None:
    """Red test for the typo fallback: 3 of the 4 lexemes sit in the gold chunk."""
    _run, _tmp, _capsys = built
    frog = "2019-attention-based-frog-locomotion-study.pdf"
    phrase = "novel efficient locomotion model"
    with pg_engine.connect() as conn:
        # The oracle's own check that the premise holds: exact fails, relaxed matches.
        assert _arm_reaches(conn, phrase, frog) == (False, True)
        doc_id = conn.execute(
            text("select id from source_documents where source_path like :p"),
            {"p": f"%/{frog}"},
        ).scalar_one()
        assert not harness.matches_document(conn, phrase, doc_id)
        assert harness.lexical_arm_can_reach(conn, phrase, doc_id)
        assert harness.build_unmatchable_set(conn, [(doc_id, f"/docs/{frog}")], 2) == []


@pytest.mark.pg
def test_a_break_is_resolved_by_what_other_documents_spell(built, pg_engine, pg_session) -> None:
    """Postgres's parser decides: `physics-constrained` is a compound lexeme of its own.

    Text spelling the words apart does not attest the hyphenated form, so a
    break is kept hyphenated only once some other document spells it that way.
    """
    _run, _tmp, _capsys = built
    raw = "training a physics-\nconstrained model"
    seed_active_vector_collection(
        pg_session,
        collection="papers",
        source_path="/docs/2016-apart.pdf",
        chunks=[("Physics constrained by symmetry.", VEC)],
        status="superseded",
    )
    pg_session.commit()
    with pg_engine.connect() as conn:
        gold = conn.execute(
            text("select id from source_documents where source_path like :p"),
            {"p": "%/2021-zorbulating-gradient-quixotic-networks.pdf"},
        ).scalar_one()
        assert harness.resolve_break_joins(conn, raw, gold) is None
    seed_active_vector_collection(
        pg_session,
        collection="papers",
        source_path="/docs/2017-compound.pdf",
        chunks=[("A physics-constrained solver.", VEC)],
        status="superseded",
    )
    pg_session.commit()
    with pg_engine.connect() as conn:
        assert harness.resolve_break_joins(conn, raw, gold) == frozenset(
            {("physics", "constrained")}
        )
        assert harness.resolve_break_joins(conn, "max- imizing the likelihood", gold) == (
            frozenset()
        )
