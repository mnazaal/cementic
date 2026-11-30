"""Wave A diagnostics in scripts/measure_retrieval_quality.py: pure halves only.

The read-only guard, `ties`, `explain` and the `score` variants are thin shells
over the functions tested here; the shells are exercised against Postgres in
tests/integration/test_measure_diagnostics_pg.py.

Fixtures are synthetic text. The repository is public and the query files that
produce the real numbers live outside it.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from sqlalchemy.engine import make_url

from cementic.vector_store import lexical_sql

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "measure_retrieval_quality.py"
_spec = importlib.util.spec_from_file_location("measure_diagnostics_under_test", _PATH)
assert _spec is not None and _spec.loader is not None
harness = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = harness
_spec.loader.exec_module(harness)

CFG = "english"


class TestReadOnlyUrl:
    def test_adds_the_read_only_session_option(self) -> None:
        url = harness.read_only_url(make_url("postgresql+psycopg://u:p@h/db"))
        assert url.query["options"] == "-c default_transaction_read_only=on"

    def test_keeps_options_already_on_the_url(self) -> None:
        url = harness.read_only_url(
            make_url("postgresql+psycopg://u:p@h/db?options=-c%20statement_timeout%3D5s")
        )
        options = str(url.query["options"])
        assert "statement_timeout=5s" in options
        assert "default_transaction_read_only=on" in options

    def test_leaves_host_database_and_password_alone(self) -> None:
        url = harness.read_only_url(make_url("postgresql+psycopg://u:p@h:5/db"))
        assert (url.host, url.port, url.database, url.password) == ("h", 5, "db", "p")

    def test_is_idempotent(self) -> None:
        once = harness.read_only_url(make_url("postgresql+psycopg://u:p@h/db"))
        assert harness.read_only_url(once) == once


class TestGuardedConfig:
    def test_every_url_the_config_hands_out_is_read_only(self) -> None:
        config = harness.guarded_config()
        assert "default_transaction_read_only=on" in str(config.database.url.query["options"])


class TestFuzzyRefusal:
    def test_trigram_scan_is_refused_with_a_message(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        args = harness.argparse.Namespace(no_trigram=False)
        assert harness.refuse_trigram(args) == 1
        err = capsys.readouterr().err
        assert "read-only" in err and "--no-trigram" in err

    def test_relaxed_only_run_is_not_refused(self) -> None:
        assert harness.refuse_trigram(harness.argparse.Namespace(no_trigram=True)) is None


class TestLexicalVariants:
    def kwargs(self) -> dict[str, object]:
        return {"text_config": CFG}

    def test_default_variant_is_the_shipped_function_itself(self) -> None:
        assert harness.lexical_sql_for("shipped") is lexical_sql

    @pytest.mark.parametrize("relaxed", [False, True])
    def test_default_variant_sql_is_byte_identical(self, relaxed: bool) -> None:
        got = harness.lexical_sql_for("shipped")(7, text_config=CFG, relaxed=relaxed)
        assert got == lexical_sql(7, text_config=CFG, relaxed=relaxed)

    def test_unknown_variant_is_refused(self) -> None:
        with pytest.raises(ValueError, match="unknown"):
            harness.lexical_sql_for("nope")

    def test_scoped_variant_filters_scope_inside_the_pool_limit(self) -> None:
        sql = harness.lexical_sql_for("scoped-lexical")(3, text_config=CFG)
        inner = sql[sql.index("FROM (") : sql.index("LIMIT :pool")]
        for column in ("collection", "chunk_profile_id", "extractor_profile_id"):
            assert f"ev0.{column} = :{column}" in inner
        assert "embedding_vectors_p3" in inner

    def test_scoped_variant_keeps_the_shipped_match_and_rank_expressions(self) -> None:
        shipped = lexical_sql(3, text_config=CFG)
        scoped = harness.lexical_sql_for("scoped-lexical")(3, text_config=CFG)
        rank = "ts_rank(to_tsvector('english', c.content), plainto_tsquery('english', :query))"
        assert rank in shipped and rank in scoped
        assert "to_tsvector('english', c0.content) @@ plainto_tsquery('english', :query)" in scoped

    def test_scoped_variant_keeps_the_relaxed_expressions(self) -> None:
        scoped = harness.lexical_sql_for("scoped-lexical")(3, text_config=CFG, relaxed=True)
        assert "CAST(:tsq AS tsquery)" in scoped and "CAST(:orq AS tsquery)" in scoped

    def test_scoped_variant_binds_the_shipped_parameters(self) -> None:
        shipped = lexical_sql(3, text_config=CFG)
        scoped = harness.lexical_sql_for("scoped-lexical")(3, text_config=CFG)
        names = {
            ":query",
            ":collection",
            ":chunk_profile_id",
            ":extractor_profile_id",
            ":pool",
            ":k",
        }
        assert {n for n in names if n in shipped} == {n for n in names if n in scoped} == names

    def test_tiebreak_variant_only_adds_the_secondary_sort_key(self) -> None:
        shipped = lexical_sql(3, text_config=CFG)
        tie = harness.lexical_sql_for("lexical-tiebreak")(3, text_config=CFG)
        assert tie.endswith(" DESC, c.document_id, c.chunk_index LIMIT :k")
        assert (
            tie.replace(", chunk_index", "").replace(
                " DESC, c.document_id, c.chunk_index LIMIT :k", " DESC LIMIT :k"
            )
            == shipped
        )

    def test_swap_patches_and_restores_the_search_module(self) -> None:
        original = harness.search_module.lexical_sql
        with harness.swapped_lexical_sql("scoped-lexical"):
            assert harness.search_module.lexical_sql is harness.scoped_lexical_sql
        assert harness.search_module.lexical_sql is original

    def test_swap_restores_after_an_error(self) -> None:
        original = harness.search_module.lexical_sql
        with pytest.raises(RuntimeError), harness.swapped_lexical_sql("lexical-tiebreak"):
            raise RuntimeError("boom")
        assert harness.search_module.lexical_sql is original

    def test_shipped_swap_installs_nothing(self) -> None:
        original = harness.search_module.lexical_sql
        with harness.swapped_lexical_sql("shipped"):
            assert harness.search_module.lexical_sql is original


class TestRankEncoding:
    def test_unranked_round_trips_through_its_one_marker(self) -> None:
        encoded = harness.encode_rank(float(harness.UNRANKED))
        assert encoded == "UNRANKED"
        assert harness.decode_rank(encoded) == harness.UNRANKED

    def test_a_rank_round_trips_as_an_integer(self) -> None:
        assert harness.encode_rank(3.0) == 3
        assert harness.decode_rank(3) == 3

    def test_decode_refuses_another_absence_marker(self) -> None:
        for bad in ("inf", None, "none", -1, 0, float("inf")):
            with pytest.raises(ValueError):
                harness.decode_rank(bad)


def record(index: int, kind: str, rank: int | str) -> dict[str, object]:
    return {"id": index, "query": f"q{index}", "kind": kind, "rank": rank}


class TestRankRecords:
    def test_one_record_per_query_with_position_as_id(self) -> None:
        queries = [harness.Query("a", "g1", "k1"), harness.Query("b", "g2", "k2")]
        got = harness.rank_records(queries, [1.0, float(harness.UNRANKED)])
        assert got == [
            {"id": 0, "query": "a", "kind": "k1", "rank": 1},
            {"id": 1, "query": "b", "kind": "k2", "rank": "UNRANKED"},
        ]

    def test_length_mismatch_is_refused(self) -> None:
        with pytest.raises(ValueError):
            harness.rank_records([harness.Query("a", "g", "k")], [])


class TestPairRanks:
    def test_counts_wins_losses_and_p_per_kind_with_the_existing_helpers(self) -> None:
        base = [record(i, "k", 5) for i in range(12)] + [record(12, "other", 1)]
        var = [record(i, "k", 2) for i in range(12)] + [record(12, "other", 3)]
        got = harness.pair_ranks(base, var)
        assert got["k"]["n"] == 12
        assert (got["k"]["better"], got["k"]["worse"]) == (12, 0)
        assert got["k"]["p"] == pytest.approx(harness.sign_test(12, 0))
        assert got["k"]["p"] < 0.01
        assert (got["other"]["better"], got["other"]["worse"]) == (0, 1)

    def test_recall_at_1_pairing_ignores_movement_below_the_top(self) -> None:
        base = [record(0, "k", 8), record(1, "k", 2)]
        var = [record(0, "k", 3), record(1, "k", 1)]
        got = harness.pair_ranks(base, var)["k"]
        assert (got["better"], got["worse"]) == (2, 0)
        assert (got["better_at_1"], got["worse_at_1"]) == (1, 0)

    def test_unranked_is_worse_than_any_rank(self) -> None:
        base = [record(0, "k", "UNRANKED")]
        var = [record(0, "k", 40)]
        got = harness.pair_ranks(base, var)["k"]
        assert (got["better"], got["worse"]) == (1, 0)
        got = harness.pair_ranks(var, base)["k"]
        assert (got["better"], got["worse"]) == (0, 1)

    def test_pairs_by_id_not_by_file_order(self) -> None:
        base = [record(0, "k", 1), record(1, "k", 9)]
        var = [record(1, "k", 2), record(0, "k", 1)]
        got = harness.pair_ranks(base, var)["k"]
        assert (got["better"], got["worse"]) == (1, 0)

    def test_files_over_different_queries_are_refused(self) -> None:
        base = [record(0, "k", 1)]
        other = [{"id": 0, "query": "different", "kind": "k", "rank": 1}]
        with pytest.raises(ValueError, match="same queries"):
            harness.pair_ranks(base, other)
        with pytest.raises(ValueError, match="same queries"):
            harness.pair_ranks(base, [record(1, "k", 1)])

    def test_format_names_the_kind_and_the_rule_threshold(self) -> None:
        got = harness.pair_ranks([record(0, "k", 5)], [record(0, "k", 1)])
        text = harness.format_pairing(got)
        assert "k" in text and "p" in text


class TestRankFiles:
    def test_write_then_load_round_trips(self, tmp_path: Path) -> None:
        records = [record(0, "k", 1), record(1, "k", "UNRANKED")]
        path = tmp_path / "ranks.json"
        harness.write_rank_file(
            path, variant="shipped", queries="q.json", depth=50, records=records
        )
        loaded = harness.load_rank_file(path)
        assert loaded == records
        assert json.loads(path.read_text())["variant"] == "shipped"

    def test_write_creates_the_missing_directory(self, tmp_path: Path) -> None:
        # The default eval directory may not exist yet; a whole score run's
        # ranks must not die on FileNotFoundError at the very end.
        path = tmp_path / "not" / "yet" / "ranks.json"
        harness.write_rank_file(
            path, variant="shipped", queries="q.json", depth=50, records=[record(0, "k", 1)]
        )
        assert harness.load_rank_file(path) == [record(0, "k", 1)]

    def test_settings_round_trip_including_the_lexical_pool(self, tmp_path: Path) -> None:
        path = tmp_path / "ranks.json"
        harness.write_rank_file(
            path, variant="v", queries="q.json", depth=50, lexical_pool=2000, records=[]
        )
        assert harness.load_rank_settings(path) == {
            "variant": "v", "queries": "q.json", "depth": 50, "lexical_pool": 2000
        }


class TestAdoptionRule:
    """The pre-registered rule, decided by the user 2026-11-30: any gold-rank
    movement within the top 10, pooled over every set at p < 0.01, and no
    single set worse at p < 0.05."""

    def test_ranks_past_the_cutoff_compare_equal(self) -> None:
        assert [harness.clip_rank(r, 10) for r in (1, 10, 11, 49, harness.UNRANKED)] == [
            1, 10, 11, 11, 11
        ]

    def test_a_move_beyond_the_top_ten_is_not_counted(self) -> None:
        got = harness.pair_ranks(
            [record(0, "k", 30), record(1, "k", 12), record(2, "k", 11)],
            [record(0, "k", 20), record(1, "k", 9), record(2, "k", "UNRANKED")],
        )["k"]
        assert (got["better_top10"], got["worse_top10"]) == (1, 0)

    def test_pooled_win_with_no_losing_set_passes(self) -> None:
        verdict = harness.adoption_verdict({"a": (10, 0), "b": (6, 1), "c": (0, 0)})
        assert (verdict["better"], verdict["worse"]) == (16, 1)
        assert verdict["p"] < 0.01 and verdict["losing_sets"] == [] and verdict["passed"]

    def test_a_set_worse_at_p_005_fails_the_rule_despite_a_pooled_win(self) -> None:
        # 40/0 pooled win, but set b is 0 better / 6 worse: p = 0.031 < 0.05.
        verdict = harness.adoption_verdict({"a": (40, 0), "b": (0, 6)})
        assert verdict["p"] < 0.01
        assert verdict["losing_sets"] == ["b"] and not verdict["passed"]

    def test_a_set_worse_but_not_significantly_is_not_a_loss(self) -> None:
        verdict = harness.adoption_verdict({"a": (20, 0), "b": (0, 3)})  # b: p = 0.25
        assert verdict["losing_sets"] == [] and verdict["passed"]

    def test_no_pooled_significance_fails(self) -> None:
        verdict = harness.adoption_verdict({"a": (3, 1)})
        assert not verdict["passed"]

    def test_a_pooled_significant_loss_fails(self) -> None:
        verdict = harness.adoption_verdict({"a": (0, 20)})
        assert verdict["p"] < 0.01 and not verdict["passed"]

    def test_the_verdict_reads_top_ten_not_any_rank(self) -> None:
        # Twelve queries all move 30 -> 20: any-rank 12/0 (p < 0.001), top-10 0/0.
        pairing = harness.pair_ranks(
            [record(i, "k", 30) for i in range(12)], [record(i, "k", 20) for i in range(12)]
        )
        assert pairing["k"]["better"] == 12
        assert "rule: FAIL" in harness.format_pairing(pairing)

    def test_ranks_scored_shallower_than_the_cutoff_are_refused(self) -> None:
        shallow = {"variant": "v", "queries": "q", "depth": 5, "lexical_pool": 2000}
        with pytest.raises(ValueError, match="depth"):
            harness.check_comparable(shallow, {**shallow, "variant": "w"})

    def test_pair_pools_every_file_pair_into_one_verdict(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # Phase 2 scores two query files; "pooled over every query set" spans
        # both. Each pair alone is 6/0 (p = 0.031, FAIL); pooled 12/0 PASSes.
        from argparse import Namespace

        def write(name: str, variant: str, queries: str, rank: int) -> str:
            path = tmp_path / f"{name}.json"
            return self.ranks(path, variant=variant, queries=queries, rank=rank)

        args = Namespace(
            baseline=write("control-base", self.S, "c.q", 5),
            variant=write("control-var", self.V, "c.q", 1),
            also=[[write("hard-base", self.S, "h.q", 5), write("hard-var", self.V, "h.q", 1)]],
            json=True,
        )
        assert harness.command_pair(args) == 0
        out = capsys.readouterr().out
        assert out.count("rule: PASS") == 1
        # One set per file, kept apart even though both are called "title".
        assert "1:control-base:title" in out and "2:hard-base:title" in out
        assert '"passed": true' in out  # --json carries the verdict

    S, V = "shipped", "scoped-lexical"

    @staticmethod
    def ranks(
        path: Path, *, variant: str, queries: str, rank: int, text: str | None = None
    ) -> str:
        # Query text follows the query file (or `text`), as real files differ.
        path.parent.mkdir(parents=True, exist_ok=True)
        records = [
            {**record(i, "title", rank), "query": f"{text or queries}:{i}"} for i in range(6)
        ]
        harness.write_rank_file(
            path, variant=variant, queries=queries, depth=50, lexical_pool=2000,
            records=records,
        )
        return str(path)

    def test_same_named_files_in_two_folders_stay_two_sets(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # ctl/shipped.json and a3/shipped.json: a stem-only label collided and
        # the second file's title row silently replaced the first's.
        from argparse import Namespace

        def pair(folder: str) -> list[str]:
            q, d = f"{folder}/queries.json", tmp_path / folder
            return [
                self.ranks(d / "shipped.json", variant=self.S, queries=q, rank=5),
                self.ranks(d / "scoped.json", variant=self.V, queries=q, rank=1),
            ]

        (base, var), also = pair("ctl"), pair("a3")
        args = Namespace(baseline=base, variant=var, also=[also], json=False)
        assert harness.command_pair(args) == 0
        out = capsys.readouterr().out
        assert "better 12 / worse 0" in out and out.count(":title") == 2

    def test_pairs_of_different_variants_are_refused(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from argparse import Namespace

        args = Namespace(
            baseline=self.ranks(tmp_path / "a.json", variant=self.S, queries="c.q", rank=5),
            variant=self.ranks(tmp_path / "b.json", variant=self.V, queries="c.q", rank=1),
            also=[[
                self.ranks(tmp_path / "c.json", variant=self.S, queries="h.q", rank=5),
                self.ranks(tmp_path / "d.json", variant="lexical-tiebreak", queries="h.q", rank=1),
            ]],
            json=False,
        )
        assert harness.command_pair(args) == 1
        assert "one verdict, one variant" in capsys.readouterr().err

    def test_one_query_file_spelled_two_ways_is_refused(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # The recorded path is as typed: c.q and ./c.q are one file, so the
        # check reads the queries themselves, not the path.
        from argparse import Namespace

        def pair(tag: str, queries: str) -> list[str]:
            same = {"queries": queries, "text": "c"}
            return [
                self.ranks(tmp_path / f"{tag}b.json", variant=self.S, rank=5, **same),
                self.ranks(tmp_path / f"{tag}v.json", variant=self.V, rank=1, **same),
            ]

        (base, var), also = pair("1", "c.q"), pair("2", "./c.q")
        args = Namespace(baseline=base, variant=var, also=[also], json=False)
        assert harness.command_pair(args) == 1
        assert "pooled twice" in capsys.readouterr().err

    def test_shared_queries_between_two_files_are_counted_not_refused(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # The control and A3 title sets can share a title; that is two sets
        # holding one query, reported so the reader can weigh it.
        from argparse import Namespace

        def write(name: str, variant: str, ids: range, rank: int) -> str:
            path = tmp_path / f"{name}.json"
            records = [record(i, "title", rank) for i in ids]
            harness.write_rank_file(
                path, variant=variant, queries=f"{name}.q", depth=50, lexical_pool=2000,
                records=records,
            )
            return str(path)

        args = Namespace(
            baseline=write("cb", self.S, range(0, 6), 5),
            variant=write("cv", self.V, range(0, 6), 1),
            also=[[write("hb", self.S, range(4, 10), 5), write("hv", self.V, range(4, 10), 1)]],
            json=False,
        )
        assert harness.command_pair(args) == 0
        assert "2 queries appear in more than one pooled file" in capsys.readouterr().out

    def test_a_variant_over_other_queries_is_refused_not_a_traceback(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from argparse import Namespace

        base = self.ranks(tmp_path / "b.json", variant=self.S, queries="c.q", rank=5)
        other = self.ranks(tmp_path / "v.json", variant=self.V, queries="h.q", rank=1)
        args = Namespace(baseline=base, variant=other, also=None, json=False)
        assert harness.command_pair(args) == 1
        assert "not over the same queries" in capsys.readouterr().err

    def test_the_overlap_note_gives_each_files_share(self) -> None:
        # A 59-of-60 overlap must not read like a 1-title one.
        a = frozenset((f"q{i}", "title") for i in range(60))
        b = frozenset((f"q{i}", "title") for i in range(1, 61))
        shared = harness.pooling_overlap([a, b])
        assert shared == 59
        assert "59 queries" in harness.format_overlap(shared, [a, b])
        assert "98% of file 1, 98% of file 2" in harness.format_overlap(shared, [a, b])

    def test_the_same_query_file_twice_is_refused(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # Pooling one file's queries twice doubles its counts.
        from argparse import Namespace

        def pair(tag: str) -> list[str]:
            return [
                self.ranks(tmp_path / f"{tag}b.json", variant=self.S, queries="c.q", rank=5),
                self.ranks(tmp_path / f"{tag}v.json", variant=self.V, queries="c.q", rank=1),
            ]

        (base, var), also = pair("1"), pair("2")
        args = Namespace(baseline=base, variant=var, also=[also], json=False)
        assert harness.command_pair(args) == 1
        assert "pooled twice" in capsys.readouterr().err

    def test_pair_refuses_an_extra_pair_scored_at_another_depth(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from argparse import Namespace

        def write(name: str, depth: int) -> str:
            path = tmp_path / f"{name}.json"
            harness.write_rank_file(
                path, variant=name, queries="q", depth=depth, lexical_pool=2000,
                records=[record(0, "k", 1)],
            )
            return str(path)

        args = Namespace(
            baseline=write("a", 50), variant=write("b", 50),
            also=[[write("c", 20), write("d", 20)]], json=False,
        )
        assert harness.command_pair(args) == 1
        assert "depth" in capsys.readouterr().err

    def test_pair_prints_the_verdict(self, capsys: pytest.CaptureFixture[str]) -> None:
        text = harness.format_pairing(
            harness.pair_ranks([record(0, "k", 5)], [record(0, "k", 1)])
        )
        assert "top-10" in text and "rule: FAIL" in text

    def test_ablate_reads_a5_by_the_same_rule(self) -> None:
        rows = {
            "a": {"shipped_lead_tiebreak": ("shipped", (0, 0, 1.0), (12, 0, 0.0005))},
            "b": {"shipped_lead_tiebreak": ("shipped", (0, 0, 1.0), (0, 1, 1.0))},
        }
        verdict = harness.a5_verdict(rows)
        assert (verdict["better"], verdict["worse"]) == (12, 1) and verdict["passed"]


class TestExplainWarmUp:
    def test_each_query_runs_both_variants_twice_and_reports_the_second_pass(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # Whichever variant runs first warms the pages the other reads; the
        # first pass is run and discarded. Pin the statement count, not the
        # printout, which a command without the warm-up prints identically.
        from argparse import Namespace
        from types import SimpleNamespace

        statements: list[str] = []

        class Conn:
            def __enter__(self) -> "Conn":
                return self

            def __exit__(self, *_exc: object) -> None:
                return None

            def execute(self, statement: object, params: object = None) -> list[tuple[str]]:
                statements.append(str(statement))
                # Cold pass 1.0 ms, warm pass 2.0 ms: the report must show the second.
                key = (str(statement), repr(params))
                seen[key] = seen.get(key, 0) + 1
                return [(f"Execution Time: {seen[key]}.0 ms",)]

        seen: dict[tuple[str, str], int] = {}

        config = SimpleNamespace(
            database=SimpleNamespace(url="x"), search=SimpleNamespace(lexical_candidate_pool=9)
        )
        monkeypatch.setattr(harness, "guarded_config", lambda config_=None: config)
        monkeypatch.setattr(
            harness, "get_engine", lambda _url: SimpleNamespace(connect=lambda: Conn())
        )
        monkeypatch.setattr(
            harness,
            "active_revision",
            lambda _conn, _collection: SimpleNamespace(
                embedding_profile_id=1, chunk_profile_id=1, extractor_profile_id=1
            ),
        )
        queries = tmp_path / "q.json"
        queries.write_text(
            json.dumps(
                {
                    "collection": "c",
                    "queries": [
                        {"query": "a", "gold": "g.pdf", "kind": "k"},
                        {"query": "b", "gold": "g.pdf", "kind": "k"},
                    ],
                }
            )
        )
        args = Namespace(queries=str(queries), sample=None, pool=None, plans=False)
        assert harness.command_explain(args) == 0
        explains = [s for s in statements if s.startswith("EXPLAIN (ANALYZE, BUFFERS)")]
        assert len(explains) == 2 * 2 * 2  # queries x passes x variants
        out = capsys.readouterr().out
        assert out.count("\nk ") == 2  # one reported row per query
        assert "2.0 ms" in out and "1.0 ms" not in out  # the warm pass is the one reported


class TestComparableRankFiles:
    BASE = {"variant": "shipped", "queries": "q.json", "depth": 50, "lexical_pool": 2000}

    def test_files_differing_only_in_variant_pair(self) -> None:
        harness.check_comparable(self.BASE, {**self.BASE, "variant": "scoped-lexical"})

    def test_a_different_depth_is_refused(self) -> None:
        # Gold ranks 11-50 would be UNRANKED on one side only: fake wins.
        with pytest.raises(ValueError, match="depth"):
            harness.check_comparable(self.BASE, {**self.BASE, "depth": 10})

    def test_a_different_lexical_pool_is_refused(self) -> None:
        with pytest.raises(ValueError, match="lexical_pool"):
            harness.check_comparable(self.BASE, {**self.BASE, "lexical_pool": 10000})

    def test_a_file_without_a_recorded_pool_is_refused(self) -> None:
        with pytest.raises(ValueError, match="lexical_pool"):
            harness.check_comparable(self.BASE, {**self.BASE, "lexical_pool": None})

    def test_pair_command_refuses_mismatched_depths_and_pairs_matching_files(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from argparse import Namespace

        def write(name: str, depth: int, rank: int) -> str:
            path = tmp_path / name
            harness.write_rank_file(
                path, variant=name, queries="q.json", depth=depth, lexical_pool=2000,
                records=[record(0, "k", rank)],
            )
            return str(path)

        base, deep, shallow = write("base", 50, 5), write("deep", 50, 1), write("shallow", 10, 1)
        assert harness.command_pair(Namespace(baseline=base, variant=shallow, json=False)) == 1
        assert "depth" in capsys.readouterr().err
        assert harness.command_pair(Namespace(baseline=base, variant=deep, json=False)) == 0
        assert "k" in capsys.readouterr().out


class TestTieStats:
    def test_all_distinct_ranks_have_no_ties(self) -> None:
        s = harness.tie_stats([0.9, 0.5, 0.1], k=2)
        assert (s["matches"], s["distinct"], s["top_group"], s["cut_in_tie"]) == (3, 3, 1, False)

    def test_counts_matches_against_distinct_values(self) -> None:
        s = harness.tie_stats([0.5, 0.5, 0.5, 0.2], k=10)
        assert (s["matches"], s["distinct"]) == (4, 2)

    def test_top_group_is_the_size_of_the_best_tied_group(self) -> None:
        assert harness.tie_stats([0.1, 0.5, 0.5, 0.5], k=10)["top_group"] == 3

    def test_cut_in_tie_when_the_kth_and_next_share_a_rank(self) -> None:
        assert harness.tie_stats([0.9, 0.5, 0.5], k=2)["cut_in_tie"] is True
        assert harness.tie_stats([0.9, 0.5, 0.5], k=3)["cut_in_tie"] is False
        assert harness.tie_stats([0.9, 0.5, 0.4], k=2)["cut_in_tie"] is False

    def test_no_matches(self) -> None:
        s = harness.tie_stats([], k=5)
        assert (s["matches"], s["distinct"], s["top_group"], s["cut_in_tie"]) == (0, 0, 0, False)


class TestSummariseTies:
    def test_pooled_ratio_and_shares_per_kind(self) -> None:
        stats = {
            "a": [
                harness.tie_stats([0.5, 0.5, 0.5, 0.5], k=2),  # all tied
                harness.tie_stats([0.9, 0.5], k=1),  # clean
                harness.tie_stats([], k=1),  # no matches
            ]
        }
        got = harness.summarise_ties(stats)["a"]
        assert got["queries"] == 3 and got["with_matches"] == 2
        assert got["matches"] == 6 and got["distinct"] == 3
        assert got["distinct_over_matches"] == pytest.approx(0.5)
        assert got["share_with_ties"] == pytest.approx(0.5)
        assert got["share_cut_in_tie"] == pytest.approx(0.5)

    def test_kind_with_no_matching_query_has_no_ratio(self) -> None:
        got = harness.summarise_ties({"a": [harness.tie_stats([], k=1)]})["a"]
        assert got["with_matches"] == 0 and got["distinct_over_matches"] is None

    def test_format_has_a_row_per_kind(self) -> None:
        text = harness.format_ties(
            harness.summarise_ties({"alpha": [harness.tie_stats([0.5, 0.5], k=1)]})
        )
        assert "alpha" in text


class TestSamplePerKind:
    def queries(self) -> list[object]:
        return [harness.Query(f"q{i}", "g", "a" if i < 10 else "b") for i in range(14)]

    def test_takes_at_most_n_per_kind_and_is_seeded(self) -> None:
        one = harness.sample_per_kind(self.queries(), 3, seed=1)
        two = harness.sample_per_kind(self.queries(), 3, seed=1)
        assert one == two
        assert sum(q.kind == "a" for q in one) == 3 and sum(q.kind == "b" for q in one) == 3

    def test_none_keeps_everything_in_file_order(self) -> None:
        assert harness.sample_per_kind(self.queries(), None, seed=1) == self.queries()

    def test_small_kind_is_kept_whole(self) -> None:
        assert sum(q.kind == "b" for q in harness.sample_per_kind(self.queries(), 9, seed=1)) == 4


PLAN_GIN = """\
Limit  (cost=1.00..2.00 rows=10 width=8) (actual time=0.5..0.6 rows=2 loops=1)
  Buffers: shared hit=30 read=4
  ->  Bitmap Heap Scan on chunks_v2  (actual time=0.1..0.2 rows=2 loops=1)
        ->  Bitmap Index Scan on ix_chunks_v2_fts  (actual time=0.1..0.1 rows=2 loops=1)
Planning Time: 0.2 ms
Execution Time: 1.25 ms""".splitlines()

PLAN_SEQ = """\
Limit  (cost=1.00..2.00 rows=10 width=8) (actual time=90..91 rows=0 loops=1)
  Buffers: shared hit=7 read=900
  ->  Seq Scan on chunks_v2 c  (actual time=90..90 rows=0 loops=1)
Execution Time: 91.5 ms""".splitlines()


class TestPlanFacts:
    def test_wraps_the_statement(self) -> None:
        assert harness.explain_statement("SELECT 1").startswith("EXPLAIN (ANALYZE, BUFFERS) ")

    def test_reads_gin_access_time_and_buffers(self) -> None:
        facts = harness.plan_facts(PLAN_GIN, index_name="ix_chunks_v2_fts")
        assert facts == {
            "uses_gin": True,
            "seq_scan_on_chunks": False,
            "seq_scans": [],
            "execution_ms": 1.25,
            "shared_hit": 30,
            "shared_read": 4,
        }

    def test_names_a_seq_scan_of_the_vector_table_beside_gin_access(self) -> None:
        # C7's cost can hide here: GIN on chunks_v2, yet the scope join walks
        # the 2.3M-row per-profile vector table.
        plan = PLAN_GIN[:4] + [
            "        ->  Seq Scan on embedding_vectors_p3 v  (actual time=0.1..80 rows=9 loops=1)"
        ] + PLAN_GIN[4:]
        facts = harness.plan_facts(plan, index_name="ix_chunks_v2_fts")
        assert facts["uses_gin"] is True
        assert facts["seq_scans"] == ["embedding_vectors_p3"]
        text = harness.format_explain([("k", facts, facts)])
        assert "GIN+SEQ" in text

    def test_flags_a_sequential_scan_of_chunks(self) -> None:
        facts = harness.plan_facts(PLAN_SEQ, index_name="ix_chunks_v2_fts")
        assert facts["uses_gin"] is False and facts["seq_scan_on_chunks"] is True
        assert facts["execution_ms"] == 91.5 and facts["shared_read"] == 900

    def test_missing_fields_are_none_not_zero(self) -> None:
        facts = harness.plan_facts(["Result"], index_name="ix")
        assert facts["execution_ms"] is None and facts["shared_hit"] is None

    def test_format_pairs_current_and_scoped(self) -> None:
        text = harness.format_explain(
            [
                (
                    "k",
                    harness.plan_facts(PLAN_GIN, "ix_chunks_v2_fts"),
                    harness.plan_facts(PLAN_SEQ, "ix_chunks_v2_fts"),
                )
            ]
        )
        assert "shipped" in text and "scoped" in text and "GIN" in text
