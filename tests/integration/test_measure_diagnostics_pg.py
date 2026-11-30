"""PostgreSQL tests of the Wave A diagnostics in scripts/measure_retrieval_quality.py.

Pins what a unit test cannot: that Postgres itself refuses a write through the
script's connection path, and that each lexical variant's SQL runs and orders as
claimed. Synthetic text only; the scratch ``*_test`` database comes from the
shared fixtures.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from cementic.db import LEXICAL_TEXT_CONFIG, get_engine
from cementic.search import Searcher, split_arms
from tests.integration.pg_helpers import cleanup_pg_tables, seed_active_vector_collection

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "measure_retrieval_quality.py"
_spec = importlib.util.spec_from_file_location("measure_diagnostics_pg_under_test", _PATH)
assert _spec is not None and _spec.loader is not None
harness = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = harness
_spec.loader.exec_module(harness)


class FakeEmbeddingClient:
    def health_check(self) -> bool:
        return True

    def format_query(self, text: str) -> str:
        return text

    def format_document(self, text: str) -> str:
        return text

    def embed(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]


def scope_params(session, collection: str, *, pool: int = 100, k: int = 50) -> dict[str, object]:
    row = session.execute(
        text(
            "SELECT embedding_profile_id, chunk_profile_id, extractor_profile_id "
            "FROM pipeline_revisions WHERE collection = :c"
        ),
        {"c": collection},
    ).one()
    return {
        "profile": row.embedding_profile_id,
        "collection": collection,
        "chunk_profile_id": row.chunk_profile_id,
        "extractor_profile_id": row.extractor_profile_id,
        "pool": pool,
        "k": k,
    }


def run_variant(session, variant: str, query: str, params: dict[str, object]) -> list:
    sql = harness.lexical_sql_for(variant)(params["profile"], text_config=LEXICAL_TEXT_CONFIG)
    bound = {key: value for key, value in params.items() if key != "profile"}
    return session.execute(text(sql), {"query": query, **bound}).fetchall()


@pytest.mark.pg
def test_the_guarded_connection_path_refuses_writes(pg_engine, pg_config) -> None:
    config = harness.guarded_config(pg_config)
    engine = get_engine(config.database.url)
    try:
        with engine.connect() as conn:
            assert conn.execute(text("SHOW default_transaction_read_only")).scalar() == "on"
            with pytest.raises(DBAPIError, match="read-only transaction"):
                conn.execute(text("CREATE TABLE measure_guard_probe (x integer)"))
        with engine.connect() as conn:
            with pytest.raises(DBAPIError, match="read-only transaction"):
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS pg_trgm"))
        # Reads still work. A fresh connection: the refused write above
        # aborted that one's transaction, as Postgres does for any error.
        with engine.connect() as conn:
            assert conn.execute(text("SELECT 1")).scalar() == 1
    finally:
        engine.dispose()


@pytest.mark.pg
def test_searcher_built_from_the_guarded_config_is_read_only_too(pg_engine, pg_config) -> None:
    config = harness.guarded_config(pg_config)
    searcher = Searcher(config)
    try:
        with searcher.Session() as session:
            assert session.execute(text("SHOW default_transaction_read_only")).scalar() == "on"
            with pytest.raises(DBAPIError, match="read-only transaction"):
                session.execute(text("CREATE TABLE measure_guard_probe (x integer)"))
    finally:
        searcher.Session.kw["bind"].dispose()


@pytest.mark.pg
def test_scoped_variant_finds_what_a_full_pool_of_other_collections_starves(
    pg_engine, pg_session, pg_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C7: the shipped pool is taken before scope, so other rows can fill it."""
    cleanup_pg_tables(pg_session)
    # Seeded first, so it is first in physical order and fills a pool of one.
    seed_active_vector_collection(
        pg_session,
        collection="elsewhere",
        source_path="/docs/elsewhere.pdf",
        chunks=[("zebra in another collection", [0.0, 1.0, 0.0, 0.0])],
    )
    seed_active_vector_collection(
        pg_session,
        collection="target",
        source_path="/docs/target.pdf",
        chunks=[("zebra in the searched collection", [1.0, 0.0, 0.0, 0.0])],
    )
    pg_session.commit()
    params = scope_params(pg_session, "target", pool=1)

    shipped = run_variant(pg_session, "shipped", "zebra", params)
    scoped = run_variant(pg_session, "scoped-lexical", "zebra", params)

    assert shipped == []  # the premise: the pool was spent on the other collection
    assert [r.content for r in scoped] == ["zebra in the searched collection"]
    assert {r.collection for r in scoped} == {"target"}
    cleanup_pg_tables(pg_session)


@pytest.mark.pg
def test_swapped_variant_reaches_the_searcher_and_shipped_changes_nothing(
    pg_engine, pg_session, pg_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    cleanup_pg_tables(pg_session)
    seed_active_vector_collection(
        pg_session,
        collection="elsewhere",
        source_path="/docs/elsewhere.pdf",
        chunks=[("zebra in another collection", [0.0, 1.0, 0.0, 0.0])],
    )
    seed_active_vector_collection(
        pg_session,
        collection="target",
        source_path="/docs/target.pdf",
        chunks=[("zebra in the searched collection", [1.0, 0.0, 0.0, 0.0])],
    )
    pg_session.commit()
    monkeypatch.setattr(
        "cementic.search._create_embedding_provider",
        lambda config_json, config=None: FakeEmbeddingClient(),
    )
    config = harness.guarded_config(pg_config)
    config.search.hybrid = True
    config.search.lexical_candidate_pool = 1
    searcher = Searcher(config)
    try:

        def lexical_contents() -> list[str]:
            pool = searcher.candidates("zebra", top_k=5, collections=["target"])
            return [r["content"] for r in split_arms(pool)[1]]

        plain = lexical_contents()
        with harness.swapped_lexical_sql("shipped"):
            shipped = lexical_contents()
        with harness.swapped_lexical_sql("scoped-lexical"):
            scoped = lexical_contents()
        after = lexical_contents()
    finally:
        searcher.Session.kw["bind"].dispose()

    assert shipped == plain == after == []
    assert scoped == ["zebra in the searched collection"]
    cleanup_pg_tables(pg_session)


@pytest.mark.pg
def test_tiebreak_variant_orders_equal_ranks_by_document_then_chunk_index(
    pg_engine, pg_session, pg_config
) -> None:
    cleanup_pg_tables(pg_session)
    seed_active_vector_collection(
        pg_session,
        collection="ties",
        source_path="/docs/ties.pdf",
        chunks=[
            ("zebra alpha", [1.0, 0.0, 0.0, 0.0]),
            ("zebra beta", [1.0, 0.0, 0.0, 0.0]),
            ("zebra gamma", [1.0, 0.0, 0.0, 0.0]),
        ],
    )
    # Make physical order disagree with chunk order: the first-inserted chunk
    # becomes the last by index.
    pg_session.execute(text("UPDATE chunks_v2 SET chunk_index = 99 WHERE content = 'zebra alpha'"))
    pg_session.commit()
    params = scope_params(pg_session, "ties")

    rows = run_variant(pg_session, "lexical-tiebreak", "zebra", params)

    assert len({r.rank for r in rows}) == 1  # genuinely tied
    assert [r.content for r in rows] == ["zebra beta", "zebra gamma", "zebra alpha"]
    stats = harness.tie_stats([float(r.rank) for r in rows], k=2)
    assert (stats["matches"], stats["distinct"], stats["cut_in_tie"]) == (3, 1, True)
    cleanup_pg_tables(pg_session)


@pytest.mark.pg
def test_explain_statements_run_and_parse_for_both_variants(
    pg_engine, pg_session, pg_config
) -> None:
    from cementic.db import LEXICAL_INDEX_NAME

    cleanup_pg_tables(pg_session)
    seed_active_vector_collection(
        pg_session,
        collection="plans",
        source_path="/docs/plans.pdf",
        chunks=[("zebra alpha", [1.0, 0.0, 0.0, 0.0])],
    )
    pg_session.commit()
    params = scope_params(pg_session, "plans")
    bound = {key: value for key, value in params.items() if key != "profile"}
    for variant in ("shipped", "scoped-lexical"):
        sql = harness.lexical_sql_for(variant)(params["profile"], text_config=LEXICAL_TEXT_CONFIG)
        plan = [
            row[0]
            for row in pg_session.execute(
                text(harness.explain_statement(sql)), {"query": "zebra", **bound}
            )
        ]
        facts = harness.plan_facts(plan, LEXICAL_INDEX_NAME)
        assert facts["execution_ms"] is not None
        assert facts["shared_hit"] is not None
    cleanup_pg_tables(pg_session)


@pytest.mark.pg
def test_explain_command_runs_end_to_end_with_its_warm_up_pass(
    pg_session, pg_config, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    import copy
    import json
    from argparse import Namespace

    cleanup_pg_tables(pg_session)
    seed_active_vector_collection(
        pg_session,
        collection="plans",
        source_path="/docs/plans.pdf",
        chunks=[("zebra alpha", [1.0, 0.0, 0.0, 0.0])],
    )
    pg_session.commit()
    queries = tmp_path / "q.json"
    queries.write_text(
        json.dumps(
            {
                "collection": "plans",
                "queries": [
                    {"query": "zebra", "gold": "plans.pdf", "kind": "rare-token"},
                    {"query": "alpha zebra", "gold": "plans.pdf", "kind": "phrase"},
                ],
            }
        )
    )
    # guarded_config mutates the config it is given; keep the fixture clean.
    monkeypatch.setattr(harness, "get_config", lambda: copy.deepcopy(pg_config))
    args = Namespace(queries=str(queries), sample=3, pool=None, plans=True)
    assert harness.command_explain(args) == 0
    out = capsys.readouterr().out
    # --plans prints only the measured pass: one plan per variant per query.
    assert out.count("--- rare-token / shipped") == 1
    assert out.count("--- phrase / scoped-lexical") == 1
    assert "C7 anti-scope" in out
    cleanup_pg_tables(pg_session)
