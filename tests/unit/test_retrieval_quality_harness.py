"""Pure functions of scripts/measure_retrieval_quality.py.

The harness is not importable as a package -- it is a script -- so it is loaded
by path. Only the pure half is tested: everything below `Corpus probes` needs a
database and belongs to the integration suite that does not exist for scripts.

These tests exist because the perturbations are the entire epistemic content of
the perturbed sets. A `drop_interior_word` that silently produced fragments
would still score, still print a table, and the table would be wrong in exactly
the direction the experiment is looking for -- which is how the first phrase
set shipped with a 3-character floor that deleted "to" out of the middle of its
queries.
"""

from __future__ import annotations

import importlib.util
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "measure_retrieval_quality.py"
_spec = importlib.util.spec_from_file_location("measure_retrieval_quality", _PATH)
assert _spec is not None and _spec.loader is not None
harness = importlib.util.module_from_spec(_spec)
# Registered before execution because `@dataclass` resolves the defining
# module out of `sys.modules`, and raises AttributeError on None when the
# module is loaded by path without being registered first.
sys.modules[_spec.name] = harness
_spec.loader.exec_module(harness)


_ROOT_DIR = _PATH.parents[1]


def rng() -> random.Random:
    return random.Random(0)


class TestSwapAdjacentWords:
    def test_preserves_the_multiset_of_words(self) -> None:
        phrase = "rule-based approaches work well for regular"
        swapped = harness.swap_adjacent_words(phrase, rng())
        assert swapped is not None
        assert sorted(swapped.split()) == sorted(phrase.split())

    def test_changes_the_order(self) -> None:
        phrase = "key features of cities and regions"
        assert harness.swap_adjacent_words(phrase, rng()) != phrase

    def test_moves_exactly_one_adjacent_pair(self) -> None:
        words = "alpha beta gamma delta".split()
        swapped = harness.swap_adjacent_words(" ".join(words), rng())
        assert swapped is not None
        differing = [i for i, (a, b) in enumerate(zip(words, swapped.split())) if a != b]
        assert len(differing) == 2
        assert differing[1] == differing[0] + 1

    def test_refuses_a_single_word(self) -> None:
        assert harness.swap_adjacent_words("alpha", rng()) is None

    def test_does_not_leave_a_function_word_at_an_edge(self) -> None:
        # Swapping either pair strands "the" or "of" on an edge.
        assert harness.swap_adjacent_words("the alpha", rng()) is None


class TestDropInteriorWord:
    def test_removes_exactly_one_word(self) -> None:
        phrase = "prior densities of the SSM depend"
        dropped = harness.drop_interior_word(phrase, rng())
        assert dropped is not None
        assert len(dropped.split()) == len(phrase.split()) - 1

    def test_keeps_both_edges(self) -> None:
        phrase = "prior densities of the SSM depend"
        dropped = harness.drop_interior_word(phrase, rng())
        assert dropped is not None
        assert dropped.split()[0] == "prior"
        assert dropped.split()[-1] == "depend"

    def test_keeps_the_remaining_words_in_order(self) -> None:
        words = "alpha beta gamma delta".split()
        dropped = harness.drop_interior_word(" ".join(words), rng())
        assert dropped is not None
        assert [w for w in words if w in dropped.split()] == dropped.split()

    def test_drops_short_function_words_rather_than_only_long_ones(self) -> None:
        # The defect this guards: a length floor that deletes "to" and leaves a
        # string nobody would type. Over every seed, "to" must be reachable.
        phrase = "enable planning to emerge while training"
        seen = {harness.drop_interior_word(phrase, random.Random(s)) for s in range(50)}
        assert "enable planning emerge while training" in seen

    def test_refuses_a_two_word_phrase(self) -> None:
        assert harness.drop_interior_word("alpha beta", rng()) is None


class TestTransposeCharacters:
    def test_preserves_word_count(self) -> None:
        phrase = "apparently contradictory phenomenon has become increasingly"
        typo = harness.transpose_characters(phrase, rng())
        assert typo is not None
        assert len(typo.split()) == len(phrase.split())

    def test_damages_the_longest_word(self) -> None:
        phrase = "quick extraordinarily red foxes"
        typo = harness.transpose_characters(phrase, rng())
        assert typo is not None
        changed = [(a, b) for a, b in zip(phrase.split(), typo.split()) if a != b]
        assert len(changed) == 1
        assert changed[0][0] == "extraordinarily"

    def test_refuses_a_phrase_whose_edge_is_already_a_function_word(self) -> None:
        # Not reachable from a real query set -- `phrase_candidates` bars such
        # edges when drawing -- but the perturbations must not be the thing
        # that introduces one.
        assert harness.transpose_characters("the extraordinarily fox", rng()) is None

    def test_the_damaged_word_is_an_anagram_of_the_original(self) -> None:
        phrase = "alpha extraordinarily beta"
        typo = harness.transpose_characters(phrase, rng())
        assert typo is not None
        changed = [(a, b) for a, b in zip(phrase.split(), typo.split()) if a != b]
        assert sorted(changed[0][0]) == sorted(changed[0][1])

    def test_actually_changes_the_word(self) -> None:
        phrase = "alpha extraordinarily beta"
        assert harness.transpose_characters(phrase, rng()) != phrase

    def test_refuses_when_every_word_is_too_short(self) -> None:
        assert harness.transpose_characters("a bc de", rng()) is None

    def test_skips_a_word_whose_characters_all_repeat(self) -> None:
        # "aaaa" has no transposition that changes it; the longer real word
        # must be damaged instead of returning the phrase unchanged.
        typo = harness.transpose_characters("aaaa gamma", rng())
        assert typo is not None
        assert typo.split()[0] == "aaaa"
        assert typo.split()[1] != "gamma"


class TestHasFunctionWordEdge:
    @pytest.mark.parametrize("phrase", ["the alpha beta", "alpha beta of", "The alpha beta"])
    def test_rejects_an_edge_function_word(self, phrase: str) -> None:
        assert harness.has_function_word_edge(phrase.split())

    def test_allows_one_in_the_middle(self) -> None:
        assert not harness.has_function_word_edge("alpha of beta".split())

    def test_an_empty_list_has_no_edge(self) -> None:
        assert not harness.has_function_word_edge([])


class TestPerturbedQueries:
    def source(self) -> list[object]:
        return [
            harness.Query(query="prior densities of the SSM depend", gold="a.pdf", kind="phrase"),
            harness.Query(query="key features of cities and regions", gold="b.pdf", kind="phrase"),
            harness.Query(query="Hochreiter", gold="c.pdf", kind="rare-token"),
        ]

    def test_derives_only_from_the_phrase_set(self) -> None:
        derived = harness.perturbed_queries(self.source())
        assert {q.kind for q in derived} == set(harness.PERTURBED_KINDS)
        assert all(q.gold in {"a.pdf", "b.pdf"} for q in derived)

    def test_carries_the_gold_label_of_its_source(self) -> None:
        # The pairing that makes the comparison a paired one. If a perturbed
        # query kept the wrong gold, every score would be zero and it would
        # read as a finding.
        derived = harness.perturbed_queries(self.source())
        by_gold = {q.gold for q in derived if "SSM" in q.query or "ssm" in q.query.lower()}
        assert by_gold == {"a.pdf"}

    def test_is_deterministic(self) -> None:
        first = harness.perturbed_queries(self.source())
        second = harness.perturbed_queries(self.source())
        assert [(q.query, q.gold, q.kind) for q in first] == [
            (q.query, q.gold, q.kind) for q in second
        ]

    def test_does_not_depend_on_source_order(self) -> None:
        forward = harness.perturbed_queries(self.source())
        backward = harness.perturbed_queries(list(reversed(self.source())))
        assert {(q.query, q.kind) for q in forward} == {(q.query, q.kind) for q in backward}

    def test_never_reproduces_its_source_verbatim(self) -> None:
        originals = {q.query for q in self.source()}
        assert not originals & {q.query for q in harness.perturbed_queries(self.source())}

    def test_is_idempotent_over_its_own_output(self) -> None:
        # What `perturb` relies on to be rerunnable: derived kinds are not
        # themselves a source, so a second pass adds nothing.
        derived = harness.perturbed_queries(self.source())
        assert harness.perturbed_queries(derived) == []


def record(vector, lexical, *, gold="g", shipped_lead="vector", kind="phrase"):
    return harness.ArmRecord(
        query="q", gold=gold, kind=kind, vector=vector, lexical=lexical,
        shipped_lead=shipped_lead,
    )


class TestFusedRanking:
    def test_the_lead_owns_rank_one(self) -> None:
        vector, lexical = ["v", "x"], ["l", "x"]
        assert harness.fused_ranking(vector, lexical, "vector", 10)[0] == "v"
        assert harness.fused_ranking(vector, lexical, "lexical", 10)[0] == "l"

    def test_no_lead_puts_the_document_both_arms_found_first(self) -> None:
        # Plain RRF: "x" is second in both arms and outscores each arm's top.
        assert harness.fused_ranking(["v", "x"], ["l", "x"], None, 10)[0] == "x"

    def test_is_cut_to_depth(self) -> None:
        vector = [f"d{i}" for i in range(30)]
        assert len(harness.fused_ranking(vector, ["d0"], "vector", 10)) == 10

    def test_one_empty_arm_collapses_documents_before_cutting(self) -> None:
        # `_merge_arms` returns one row per document with an arm empty, so a
        # document repeated across chunk rows does not use up a slot.
        vector = ["a", "a", "b", "c"]
        assert harness.fused_ranking(vector, [], "lexical", 2) == ["a", "b"]
        assert harness.fused_ranking([], vector, "vector", 3) == ["a", "b", "c"]


class TestPolicyRanking:
    def test_shipped_follows_the_recorded_lead(self) -> None:
        rec = record(["v"], ["l"], shipped_lead="lexical")
        assert harness.policy_ranking(rec, "shipped", 10)[0] == "l"

    def test_oracle_takes_the_lead_that_ranks_gold_higher(self) -> None:
        rec = record(["v", "x"], ["g", "x"], gold="g")
        assert harness.policy_ranking(rec, "oracle", 10)[0] == "g"

    def test_oracle_keeps_vector_lead_on_a_tie(self) -> None:
        rec = record(["v", "x"], ["l", "x"], gold="absent")
        assert harness.policy_ranking(rec, "oracle", 10)[0] == "v"

    def test_an_unknown_policy_is_refused(self) -> None:
        with pytest.raises(ValueError, match="unknown policy"):
            harness.policy_ranking(record(["v"], ["l"]), "coin", 10)

    def test_vector_only_is_the_vector_arm_alone(self) -> None:
        """The strongest fair baseline: no fusion, no routing."""
        rec = record(["a.pdf", "b.pdf"], ["z.pdf"])
        assert harness.policy_ranking(rec, "vector_only", 10) == ["a.pdf", "b.pdf"]

    def test_lexical_only_is_the_lexical_arm_alone(self) -> None:
        rec = record(["a.pdf", "b.pdf"], ["z.pdf"])
        assert harness.policy_ranking(rec, "lexical_only", 10) == ["z.pdf"]

    def test_a_single_arm_policy_still_cuts_to_depth(self) -> None:
        rec = record(["a.pdf", "b.pdf", "c.pdf"], ["z.pdf"])
        assert harness.policy_ranking(rec, "vector_only", 2) == ["a.pdf", "b.pdf"]

    def test_a_single_arm_policy_collapses_a_document_to_its_best_chunk(self) -> None:
        rec = record(["a.pdf", "a.pdf", "b.pdf"], ["z.pdf"])
        assert harness.policy_ranking(rec, "vector_only", 10) == ["a.pdf", "b.pdf"]


class TestLeadTiebreak:
    """A5: exact score ties broken by the leading arm's rank, not by arm order."""

    VECTOR = ["v1", "v2", "v3"]
    LEXICAL = ["l1", "l2", "l3"]

    def test_shipped_fusion_hands_the_tie_to_the_vector_arm(self) -> None:
        # The behaviour the new policy exists to differ from.
        shipped = harness.fused_ranking(self.VECTOR, self.LEXICAL, "lexical", 10)
        assert shipped == ["l1", "v1", "v2", "l2", "v3", "l3"]

    def test_lexical_lead_keeps_lexical_rank_two_at_position_three(self) -> None:
        tied = harness.lead_tiebreak_ranking(self.VECTOR, self.LEXICAL, "lexical", 10)
        assert tied == ["l1", "v1", "l2", "v2", "l3", "v3"]

    def test_a_tie_between_two_shared_documents_follows_the_leading_arms_rank(self) -> None:
        # a and b both score 1/62 + 1/63 (above x's lone 1/61); lexical ranks
        # b above a. A key that only asked "is it in the leading arm?" would
        # keep shipped's a, b.
        vector, lexical = ["x", "a", "b"], ["y", "b", "a"]
        assert harness.fused_ranking(vector, lexical, "lexical", 10) == ["y", "a", "b", "x"]
        assert harness.lead_tiebreak_ranking(vector, lexical, "lexical", 10) == [
            "y", "b", "a", "x"
        ]

    def test_the_policy_row_reaches_it_through_policy_ranking(self) -> None:
        rec = record(self.VECTOR, self.LEXICAL, shipped_lead="lexical")
        assert harness.policy_ranking(rec, "shipped_lead_tiebreak", 10)[2] == "l2"
        assert harness.policy_ranking(rec, "lexical_lead_tiebreak", 10)[2] == "l2"
        assert harness.policy_ranking(rec, "vector_lead_tiebreak", 10)[2] == "v2"

    def test_identical_to_shipped_when_the_lead_is_vector(self) -> None:
        rec = record(self.VECTOR, self.LEXICAL, shipped_lead="vector")
        assert harness.policy_ranking(rec, "shipped_lead_tiebreak", 10) == (
            harness.policy_ranking(rec, "shipped", 10)
        )
        assert harness.policy_ranking(rec, "vector_lead_tiebreak", 10) == (
            harness.policy_ranking(rec, "vector", 10)
        )

    def test_identical_to_shipped_when_no_scores_tie(self) -> None:
        # a: 1/61 + 1/62; c: 1/63 + 1/61; b: 1/62 -- no two share a score.
        rec = record(["a", "b", "c"], ["c", "a"], shipped_lead="lexical")
        assert harness.policy_ranking(rec, "shipped_lead_tiebreak", 10) == (
            harness.policy_ranking(rec, "shipped", 10)
        )

    def test_an_empty_arm_collapses_like_the_fused_path(self) -> None:
        assert harness.lead_tiebreak_ranking(["a", "a", "b"], [], "lexical", 10) == ["a", "b"]

    def test_it_cuts_to_depth(self) -> None:
        assert len(harness.lead_tiebreak_ranking(self.VECTOR, self.LEXICAL, "lexical", 3)) == 3

    def test_existing_policies_are_unchanged(self) -> None:
        rec = record(self.VECTOR, self.LEXICAL, shipped_lead="lexical")
        # Literal orders, so a change to the shared fusion code cannot pass
        # by moving both sides of the comparison at once.
        assert harness.policy_ranking(rec, "shipped", 10) == ["l1", "v1", "v2", "l2", "v3", "l3"]
        assert harness.policy_ranking(rec, "none", 10) == ["v1", "l1", "v2", "l2", "v3", "l3"]
        assert harness.POLICIES[:7] == (
            "shipped", "none", "vector", "lexical", "vector_only", "lexical_only", "oracle"
        )


class TestAblateOverSeveralCaches:
    """`arms` caches one query file; A5's rule pools every set, so `ablate`
    reads several caches into one verdict, keeping each file's sets apart."""

    @staticmethod
    def cache(
        path: Path, n: int, arm_limit: int = 50, queries: str | None = None,
        text: str | None = None,
    ) -> str:
        # shipped: l1, v1, v2, g; tie-break: l1, v1, g, v2 -- gold 4 -> 3.
        # Query text follows the cache's path (or `text`), as real files differ.
        rec = record(["v1", "v2"], ["l1", "g"], gold="g", shipped_lead="lexical", kind="title")
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "queries": queries or str(path) + ".q",
            "arm_limit": arm_limit,
            "records": [{**asdict(rec), "query": f"{text or path}:{i}"} for i in range(n)],
        }
        path.write_text(json.dumps(payload))
        return str(path)

    def test_same_named_caches_in_two_folders_stay_two_sets(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # A stem-only label merged the two files' title sets, so the per-set
        # loss check read one merged set.
        from argparse import Namespace

        arms = [self.cache(tmp_path / d / "arms.json", 6) for d in ("ctl", "a3")]
        assert harness.command_ablate(Namespace(arms=arms, depth=10)) == 0
        out = capsys.readouterr().out
        assert "1:arms:title" in out and "2:arms:title" in out

    def test_the_same_query_file_twice_is_refused(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from argparse import Namespace

        # Different recorded spellings, identical records: one query file.
        arms = [
            self.cache(tmp_path / "a.json", 6, queries="same.q", text="same"),
            self.cache(tmp_path / "b.json", 6, queries="./same.q", text="same"),
        ]
        assert harness.command_ablate(Namespace(arms=arms, depth=10)) == 1
        assert "pooled twice" in capsys.readouterr().err

    def test_two_caches_pool_into_one_a5_verdict(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from argparse import Namespace

        arms = [self.cache(tmp_path / "control.json", 6), self.cache(tmp_path / "hard.json", 6)]
        assert harness.command_ablate(Namespace(arms=arms, depth=10)) == 0
        out = capsys.readouterr().out
        # Each cache alone is 6/0, p = 0.031: FAIL. Pooled 12/0 passes.
        assert "A5 rule: PASS -- pooled top-10 better 12 / worse 0" in out
        assert "1:control:title" in out and "2:hard:title" in out

    def test_one_cache_keeps_its_plain_kind_names(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from argparse import Namespace

        arms = [self.cache(tmp_path / "control.json", 6)]
        assert harness.command_ablate(Namespace(arms=arms, depth=10)) == 0
        out = capsys.readouterr().out
        assert "A5 rule: FAIL" in out and "\ntitle" in out and "control:title" not in out
        assert "note:" not in out

    def test_two_caches_sharing_queries_print_the_overlap(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from argparse import Namespace

        # 6 records each; text "s" makes q s:0..s:5 in both, but b has 2 more
        # of its own, so the sets differ and only the shared 6 are noted.
        a = self.cache(tmp_path / "a.json", 6, text="s")
        b = self.cache(tmp_path / "b.json", 8, text="s")
        assert harness.command_ablate(Namespace(arms=[a, b], depth=10)) == 0
        assert "6 queries appear in more than one pooled file" in capsys.readouterr().out

    def test_a_cache_fetched_at_another_limit_is_refused(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from argparse import Namespace

        arms = [self.cache(tmp_path / "a.json", 6), self.cache(tmp_path / "b.json", 6, 20)]
        assert harness.command_ablate(Namespace(arms=arms, depth=10)) == 1
        assert "b.json" in capsys.readouterr().err

    def test_the_verdict_is_withheld_at_another_depth(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from argparse import Namespace

        arms = [self.cache(tmp_path / "control.json", 6)]
        assert harness.command_ablate(Namespace(arms=arms, depth=20)) == 0
        assert "A5 rule not read" in capsys.readouterr().out


class TestTiebreakComparison:
    def test_pairs_each_tiebreak_policy_with_its_untied_counterpart(self) -> None:
        # shipped: l1, v1, v2, g.  tie-break: l1, v1, g, v2 -- gold 4 -> 3.
        rec = record(
            ["v1", "v2"], ["l1", "g"], gold="g", shipped_lead="lexical", kind="rare-token"
        )
        out = harness.tiebreak_comparison([rec], 10)["rare-token"]
        assert out["shipped_lead_tiebreak"][0] == "shipped"
        assert out["lexical_lead_tiebreak"][0] == "lexical"
        assert out["vector_lead_tiebreak"][0] == "vector"
        assert out["shipped_lead_tiebreak"][2][:2] == (1, 0)  # any rank
        assert out["shipped_lead_tiebreak"][1][:2] == (0, 0)  # recall@1 never moves
        assert out["vector_lead_tiebreak"][2][:2] == (0, 0)

    def test_recall_at_one_is_structurally_unmoved(self) -> None:
        # Both orders pin the leading arm's first document at rank 1, so the
        # tie-break can only act below it; recall@1 therefore reads (0, 0, 1.0).
        rec = record(["v1", "g"], ["g", "v1"], gold="g", shipped_lead="lexical", kind="x")
        out = harness.tiebreak_comparison([rec], 10)["x"]
        assert out["shipped_lead_tiebreak"][1] == (0, 0, 1.0)

    def test_a_loss_is_counted_as_worse(self) -> None:
        # shipped: l1, v1, g, l2.  tie-break: l1, v1, l2, g -- gold 3 -> 4.
        rec = record(["v1", "g"], ["l1", "l2"], gold="g", shipped_lead="lexical", kind="x")
        out = harness.tiebreak_comparison([rec], 10)["x"]
        assert out["shipped_lead_tiebreak"][2][:2] == (0, 1)

    def test_format_prints_both_readings_and_p(self) -> None:
        rec = record(["v1", "v2"], ["l1", "g"], gold="g", shipped_lead="lexical", kind="k")
        rows = harness.tiebreak_comparison([rec], 10)["k"]
        text = harness.format_tiebreak_comparison("k", rows)
        assert "shipped_lead_tiebreak" in text and "p=" in text


class TestAblation:
    def test_every_policy_is_scored_for_every_set(self) -> None:
        rows = harness.ablation([record(["v", "g"], ["g", "v"])], 10)
        assert set(rows["phrase"]) == set(harness.POLICIES)
        assert {"vector_only", "lexical_only"} <= set(rows["phrase"])

    def test_a_single_arm_policy_can_lose_to_fusion(self) -> None:
        """The baseline has to be able to win or lose in the table, or the
        column proves nothing."""
        rec = record(["x.pdf", "g.pdf"], ["g.pdf"], gold="g.pdf")
        rows = harness.ablation([rec], 10)
        assert rows["phrase"]["vector_only"][1] == 1.0
        assert rows["phrase"]["vector_only"][3:] == (0, 0)

    def test_shipped_is_neither_better_nor_worse_than_itself(self) -> None:
        rows = harness.ablation([record(["v", "g"], ["g", "v"])], 10)
        assert rows["phrase"]["shipped"][3:] == (0, 0)

    def test_counts_paired_wins_and_losses_against_shipped(self) -> None:
        records = [
            record(["v", "x"], ["g", "x"], gold="g"),  # lexical lead wins this one
            record(["g", "x"], ["l", "x"], gold="g"),  # and loses this one
        ]
        rows = harness.ablation(records, 10)["phrase"]
        assert rows["lexical"][3:] == (1, 1)
        assert rows["oracle"][3:] == (1, 0)

    def test_the_oracle_is_never_worse_than_shipped(self) -> None:
        records = [
            record(["v", "g"], ["l", "g"], shipped_lead="lexical"),
            record(["g"], ["l"], shipped_lead="lexical"),
            record(["v"], ["g"], shipped_lead="vector"),
        ]
        assert harness.ablation(records, 10)["phrase"]["oracle"][4] == 0

    def test_recall_at_one_is_the_share_with_gold_first(self) -> None:
        records = [record(["g"], ["l"]), record(["v"], ["g"])]
        assert harness.ablation(records, 10)["phrase"]["vector"][0] == 0.5


class TestSpanTokenRange:
    def test_matches_the_windows_chunk_text_produces(self) -> None:
        import tiktoken

        from cementic.chunk import TOKENIZER, chunk_text

        encoding = tiktoken.get_encoding(TOKENIZER)
        body = " ".join(f"word{i}" for i in range(3000))
        tokens = encoding.encode(body)
        start, end = harness.span_token_range(320, 80, 2, 8)
        chunks = chunk_text(body, 320, 80)
        assert encoding.encode(chunks[2].content) == tokens[start : start + 320]
        assert encoding.encode(chunks[9].content) == tokens[end - 320 : end]

    def test_the_stored_span_is_2000_tokens(self) -> None:
        assert harness.span_token_range(320, 80, 2, 8) == (480, 2480)


class TestFormatFor:
    def test_nomic_uses_cementics_own_prefixes(self) -> None:
        spec = harness.MODELS["v2-moe"]
        assert harness.format_for(spec, "x", query=True) == "search_query: x"
        assert harness.format_for(spec, "x", query=False) == "search_document: x"

    def test_instruction_models_prefix_queries_only(self) -> None:
        spec = harness.MODELS["qwen3-0.6b"]
        assert harness.format_for(spec, "x", query=True).endswith("\nQuery: x")
        assert harness.format_for(spec, "x", query=False) == "x"

    def test_gemma_prefixes_both_sides(self) -> None:
        spec = harness.MODELS["gemma-300m"]
        assert harness.format_for(spec, "x", query=True) == "task: search result | query: x"
        assert harness.format_for(spec, "x", query=False) == "title: none | text: x"


class TestFormatAblation:
    def test_the_policy_column_lines_up_with_its_header(self) -> None:
        """A nine-character policy name must not push the numbers right.

        `vector_only` is longer than the `{policy:<8}` field the rows used to
        format with, so every numeric column drifted away from its heading
        (2026-11-18 review).
        """
        rows = {"vector_only": (0.5, 1.0, 0.7, 0, 0)}
        text = harness.format_ablation("rare-token", rows, n=1, depth=10)
        header, row = text.splitlines()[2], text.splitlines()[3]
        assert len(row) == len(header), (header, row)
        # The right edge of a right-aligned field is where the columns meet.
        assert row.index("0.500") + 5 == header.index("recall@1") + 8


class TestGoldRankAndMargin:
    def test_a_document_is_ranked_by_its_best_chunk(self) -> None:
        # Doc 2 owns the single best chunk; doc 1 has more good chunks.
        rank, margin = harness.gold_rank_and_margin([0.8, 0.7, 0.9], [1, 1, 2], gold=2)
        assert rank == 1
        assert margin == pytest.approx(0.1)

    def test_rank_counts_documents_not_chunks(self) -> None:
        rank, margin = harness.gold_rank_and_margin([0.9, 0.95, 0.5], [1, 1, 2], gold=2)
        assert rank == 2
        assert margin == pytest.approx(-0.45)

    def test_a_gold_document_absent_from_the_pool_is_unranked(self) -> None:
        """Absence is not a position.

        A short pool used to hand every absent gold the rank after the last
        document, so a one-document pool scored positive recall@10 for a query
        the arm never answered (2026-11-13 audit).
        """
        rank, margin = harness.gold_rank_and_margin([0.9, 0.5], [1, 2], gold=3)
        assert rank == harness.UNRANKED
        assert margin == float("-inf")


class TestOneSpellingOfWorst:
    def test_gold_rank_and_score_arm_agree_on_absent(self) -> None:
        """A miss must not be able to compare as a win against another arm's."""
        assert harness.gold_rank(["a.pdf"], "gone.pdf") == harness.UNRANKED
        assert not harness.gold_rank(["a.pdf"], "gone.pdf") < harness.UNRANKED
        assert harness.summarise([harness.gold_rank(["a.pdf"], "gone.pdf")], [0.0])[
            "recall@10"
        ] == 0.0


class TestSignTest:
    def test_reproduces_the_v1_5_runs_recorded_p_value(self) -> None:
        # PLAN.md: 133 better, 245 worse, "exact sign test p = 8.9e-09".
        assert harness.sign_test(133, 245) == pytest.approx(8.9e-09, rel=0.05)

    def test_an_even_split_is_not_significant(self) -> None:
        assert harness.sign_test(50, 50) == pytest.approx(1.0)

    def test_no_decided_pairs_is_uninformative(self) -> None:
        assert harness.sign_test(0, 0) == 1.0

    def test_is_symmetric(self) -> None:
        assert harness.sign_test(10, 30) == harness.sign_test(30, 10)


class TestSummariseAndPaired:
    def test_summarise(self) -> None:
        m = harness.summarise([1, 2, 20], [0.1, -0.1, float("-inf")])
        assert m["recall@1"] == pytest.approx(1 / 3)
        assert m["recall@10"] == pytest.approx(2 / 3)
        assert m["MRR"] == pytest.approx((1 + 0.5 + 0.05) / 3)
        assert m["margin"] == pytest.approx(0.0)

    def test_paired_counts_lower_rank_as_better(self) -> None:
        better, worse, _ = harness.paired([1, 3, 2], [2, 3, 1])
        assert (better, worse) == (1, 1)

    def test_an_unranked_gold_earns_nothing(self) -> None:
        m = harness.summarise([1, harness.UNRANKED], [0.1, float("-inf")])
        assert m["recall@1"] == pytest.approx(0.5)
        assert m["recall@10"] == pytest.approx(0.5)
        assert m["MRR"] == pytest.approx(0.5)

    def test_a_short_pool_cannot_rescue_a_missing_gold(self) -> None:
        """Pool size must not decide whether an absent gold counts."""
        np = pytest.importorskip("numpy")
        ranks, margins = harness.score_arm(np, [[1.0, 0.0]], [7], [[1.0, 0.0]], [1])
        assert ranks == [harness.UNRANKED]
        assert harness.summarise(ranks, margins)["recall@10"] == 0.0

    def test_no_shared_rows_scores_every_query_unranked(self) -> None:
        """`shared_pool` may legitimately return [] (one arm refused every row),
        and the scorer then died in numpy rather than answering (2026-11-18)."""
        np = pytest.importorskip("numpy")
        ranks, margins = harness.score_arm(np, [[1.0, 0.0]], [7], [], [], keep=[])
        assert ranks == [harness.UNRANKED]
        assert harness.summarise(ranks, margins)["recall@10"] == 0.0

    def test_summarising_nothing_is_not_a_division(self) -> None:
        m = harness.summarise([], [])
        assert m["recall@10"] == 0.0 and m["MRR"] == 0.0

    def test_a_refused_query_earns_nothing(self) -> None:
        np = pytest.importorskip("numpy")
        ranks, margins = harness.score_arm(np, [None], [7], [[1.0, 0.0]], [7])
        assert ranks == [harness.UNRANKED]
        assert harness.summarise(ranks, margins)["MRR"] == 0.0


class TestSharedPool:
    def test_keeps_rows_every_pool_has(self) -> None:
        assert harness.shared_pool([[[1], None, [1], [1]], [[1], [1], None, [1]]]) == [0, 3]

    def test_no_arms_shares_no_rows(self) -> None:
        """A baseline-only comparison asks for one arm's rows and raised
        IndexError instead of answering (2026-11-13 audit)."""
        assert harness.shared_pool([]) == []

    def test_score_arm_scores_the_rows_it_is_given(self) -> None:
        np = pytest.importorskip("numpy")
        pool = [[1.0, 0.0], [0.0, 1.0], None]
        docs = [1, 2, 3]
        own = harness.score_arm(np, [[0.0, 1.0]], [2], pool, docs)
        forced = harness.score_arm(np, [[0.0, 1.0]], [2], pool, docs, keep=[0])
        assert own[0] == [1]
        assert forced[0] == [harness.UNRANKED]  # gold has no row in the pool


class TestPunctuationDominated:
    def test_dot_leader_contents_line(self) -> None:
        assert harness.is_punctuation_dominated(". . . . . . . 117 C.5.4 Proof . . . . . .")

    def test_prose_and_equations_are_kept(self) -> None:
        assert not harness.is_punctuation_dominated("We show that x = y + 1 holds for all n.")

    def test_empty_chunk_is_dropped(self) -> None:
        assert harness.is_punctuation_dominated("  \n ")


class TestDehyphenate:
    @pytest.mark.parametrize(
        ("raw", "clean"),
        [
            ("by max- imizing the agreement", "by maximizing the agreement"),
            ("a func-\ntion of time", "a function of time"),
            ("a func- \n  tion of time", "a function of time"),
            ("a multi-\nvariate model", "a multivariate model"),
            ("well­-conducted", "well-conducted"),
        ],
    )
    def test_joins_a_split_word(self, raw: str, clean: str) -> None:
        assert harness.dehyphenate(raw) == clean

    @pytest.mark.parametrize(
        "kept",
        [
            "fixed-\nand random-effects",  # continuation is a function word
            "pre- and post-match",
            "a well-\nknown result",  # compound prefix
            "state-of-the-art",  # no break at all
            "x-\n3 and y",  # digit continuation
            "low-\nDimensional",  # capitalised continuation
        ],
    )
    def test_leaves_real_compounds(self, kept: str) -> None:
        assert harness.dehyphenate(kept) == kept

    def test_keeps_a_compound_the_document_spells_intact(self) -> None:
        text = "an over-\nparameterized net and an over-parameterized one"
        assert harness.dehyphenate(text) == text

    def test_joins_when_the_document_spells_the_word_whole(self) -> None:
        assert harness.dehyphenate("a well-\nknown fact; wellknown too").startswith("a wellknown")


class TestStructureChunks:
    def test_no_boundary_is_the_plain_window(self) -> None:
        text = "word " * 400
        plain = [c.content for c in harness.chunk_text(text, 100, 20)]
        assert harness.structure_chunks(text, 100, 20) == plain

    def test_cuts_at_headings_and_page_breaks(self) -> None:
        text = "intro text\n# Methods\nbody one\n\f\nbody two\n## Results\nbody three\n"
        assert harness.structure_chunks(text, 100, 20) == [
            "intro text\n",
            "# Methods\nbody one\n\f\n",
            "body two\n",
            "## Results\nbody three\n",
        ]

    def test_form_feed_inside_a_line_is_not_a_boundary(self) -> None:
        text = "a = \f\f det(x)\n b = c\n"
        assert harness.structure_chunks(text, 100, 20) == [text]

    def test_a_long_section_falls_back_to_the_window(self) -> None:
        text = "# Head\n" + "word " * 400
        chunks = harness.structure_chunks(text, 100, 20)
        assert len(chunks) > 3
        assert max(len(harness.tokenizer().encode(c)) for c in chunks) <= 100

    def test_a_hash_that_is_not_a_heading_is_ignored(self) -> None:
        assert harness.structure_chunks("x #notheading\n#also not", 100, 20) == [
            "x #notheading\n#also not"
        ]


class TestRiderChunks:
    def test_applies_all_three(self) -> None:
        span = "# Intro\nby max- imizing the agree-\nment\n# TOC\n" + ". " * 60 + "\n"
        assert harness.rider_chunks(span, 100, 20) == [
            "# Intro\nby maximizing the agreement\n"
        ]


class TestReconstructSpan:
    def test_rebuilds_the_span_from_overlapping_chunks(self) -> None:
        words = [f"w{i}" for i in range(2000)]
        text = " ".join(words)
        chunks = [c.content for c in harness.chunk_text(text, 1300, 325)]
        assert len(chunks) > 1
        assert harness.reconstruct_span(chunks) == text


class TestRiderVerdict:
    def test_passes_on_one_gain_and_no_loss(self) -> None:
        assert harness.rider_verdict((60, 20, 1e-5), (30, 28, 0.9))

    def test_fails_when_the_other_kind_loses(self) -> None:
        assert not harness.rider_verdict((60, 20, 1e-5), (10, 28, 0.9))

    def test_fails_without_significance(self) -> None:
        assert not harness.rider_verdict((30, 20, 0.2), (30, 28, 0.9))

    def test_rank_gains_below_first_do_not_count_toward_recall_at_1(self) -> None:
        """Regression: the rule was fed `paired`'s any-rank counts, so 30 golds
        moving 8 -> 3 outweighed 10 golds falling off rank 1, and a riders arm
        that lowered recall@1 passed."""
        control = [8] * 30 + [1] * 10 + [1] * 60
        riders = [3] * 30 + [2] * 10 + [1] * 60

        assert harness.paired(riders, control)[:2] == (30, 10)
        assert harness.paired_at_1(riders, control)[:2] == (0, 10)
        steady = harness.paired_at_1([1] * 100, [1] * 100)
        assert not harness.rider_verdict(harness.paired_at_1(riders, control), steady)
        assert not harness.rider_verdict(steady, harness.paired_at_1(riders, control))


class TestRiderCensus:
    def test_counts_what_each_rider_acts_on(self) -> None:
        census = harness.rider_census(["# A\nfunc-\ntion\n\f\nx­", "plain"])
        assert census["markdown heading lines"] == 1
        assert census["spans with a heading"] == 1
        assert census["page-break lines"] == 1
        assert census["line-break hyphens"] == 1
        assert census["line-break hyphens joined"] == 1
        assert census["soft hyphens"] == 1


def fuzzy_record(**overrides) -> "harness.FuzzyRecord":
    fields = {
        "query": "q", "gold": "g.pdf", "kind": "phrase-typo",
        "vector": ["x.pdf", "y.pdf"], "lexical": [], "shipped_lead": "vector",
        "similarity": [], "word_similarity": [], "relaxed": [],
    }
    return harness.FuzzyRecord(**{**fields, **overrides})


class TestFuzzyReport:
    def test_a_trigram_fallback_only_fills_an_empty_arm(self) -> None:
        empty = fuzzy_record(word_similarity=["g.pdf"])
        full = fuzzy_record(lexical=["x.pdf"], word_similarity=["g.pdf"])
        assert harness.fuzzy_lexical(empty, "trigram word_similarity") == ["g.pdf"]
        assert harness.fuzzy_lexical(full, "trigram word_similarity") == ["x.pdf"]

    def test_the_relaxed_arm_replaces_the_lexical_arm(self) -> None:
        record = fuzzy_record(lexical=["x.pdf"], relaxed=["g.pdf"])
        assert harness.fuzzy_lexical(record, "relaxed OR") == ["g.pdf"]

    def test_counts_wins_against_the_shipped_arm(self) -> None:
        record = fuzzy_record(word_similarity=["g.pdf"])
        rows = harness.fuzzy_report([record], depth=10)["phrase-typo"]
        assert rows["shipped"][:3] == (0.0, 0.0, 0.0)
        assert rows["trigram word_similarity"][1] == 1.0  # gold now in the top 10
        assert rows["trigram word_similarity"][3:6] == (1, 0, 1)
        assert rows["trigram similarity"][5] == 0  # never fired: ranking unchanged

    def test_reports_only_the_variants_asked_for(self) -> None:
        variants = ("shipped", "relaxed OR")
        report = harness.fuzzy_report([fuzzy_record()], depth=10, variants=variants)
        assert set(report["phrase-typo"]) == set(variants)

    def test_the_fallback_only_variant_reports_where_the_shipped_rule_fires(self) -> None:
        """`shipped` is the pre-fallback arm, so its `changed` is 0 by
        construction and the conditional rule's own fire count was
        unreportable by this table (2026-11-17 audit)."""
        fired = fuzzy_record(lexical=[], relaxed=["g.pdf"])
        unchanged = fuzzy_record(lexical=["x.pdf"], relaxed=["x.pdf"])
        rows = harness.fuzzy_report([fired, unchanged], depth=10)["phrase-typo"]
        assert rows["shipped"][5] == 0
        assert rows["relaxed OR (fallback)"][5] == 1

    def test_the_fallback_row_counts_a_fire_the_ranking_does_not_show(self) -> None:
        """A fire is not a visible move.

        The relaxed arm usually finds documents the vector arm already ranked, so
        `changed` reads 0 for a query the rule fired on -- which is most of them.
        The fire count is its own column (2026-11-18 review).
        """
        rec = fuzzy_record(lexical=[], relaxed=["x.pdf", "y.pdf"])
        rows = harness.fuzzy_report([rec], depth=10)["phrase-typo"]
        r1, r10, mrr, better, worse, changed, fired = rows["relaxed OR (fallback)"]
        assert changed == 0, "the ranking did not move"
        assert fired == 1, "the arm did"

    def test_formats_every_variant(self) -> None:
        report = harness.fuzzy_report([fuzzy_record()], depth=10)
        text = harness.format_fuzzy(report, {"phrase-typo": 1}, 10)
        for variant in harness.FUZZY_VARIANTS:
            assert variant in text


# --------------------------------------------------------------------------
# A3: the lexically unreachable kinds and the title variants
# --------------------------------------------------------------------------


class TestSplitIdentifier:
    @pytest.mark.parametrize(
        ("token", "expected"),
        [
            ("InstantNGP", "instant ngp"),
            ("FlashAttention", "flash attention"),
            ("XMLParser", "xml parser"),
            ("fooBarBaz", "foo bar baz"),
            ("snake_case_name", "snake case name"),
            ("kebab-case-name", "kebab case name"),
        ],
    )
    def test_splits_into_what_a_person_types(self, token: str, expected: str) -> None:
        assert harness.split_identifier(token) == expected

    @pytest.mark.parametrize("token", ["Kalman", "kalman", "NGP", "GPT4", ""])
    def test_single_part_tokens_are_not_identifiers(self, token: str) -> None:
        assert harness.split_identifier(token) is None


class TestIdentifierCandidates:
    def test_finds_camel_and_joined_identifiers_only(self) -> None:
        chunk = "We train InstantNGP and flash_attn on Kalman data, see well-known work."
        found = harness.identifier_candidates(chunk)
        assert "InstantNGP" in found
        assert "flash_attn" in found
        assert "Kalman" not in found

    def test_order_is_deterministic_longest_first_then_alphabetical(self) -> None:
        chunk = "BetaNet AlphaNet LongerIdentifierName"
        assert harness.identifier_candidates(chunk) == [
            "LongerIdentifierName",
            "AlphaNet",
            "BetaNet",
        ]

    @pytest.mark.parametrize(
        "token",
        [
            "FA9550-21-1-005",  # grant number
            "claude-3-7-sonnet-20250219",  # dated model id
            "hDEnciXkxNzjEimhXuUDe7AXT0eIlRu",  # encoded garbage, many parts
            "CLaboratory",  # one-letter part
            "CACTUs",  # plural tail split off an acronym
            "CapSNARKs",
            "LoRA",  # mixed-case acronyms cut into syllables
            "PaLM",
            "NeRF",
            "ConvNeXt",
        ],
    )
    def test_drops_tokens_nobody_types_as_an_identifier(self, token: str) -> None:
        assert harness.identifier_candidates(f"see {token} here") == []

    @pytest.mark.parametrize(
        "token",
        [
            "InstantNGP",
            "MuZero",
            "InceptionResNetV2",
            "BERTScore",
            "non_commercial",
            "CIFAR-100",
            "VGG-16",
            "GPT-4",
            "ROUGE-L",
            "XLNet",
            "AlphaGo",
            "R-CNN",
            "L-BFGS",
            "T5-XL",
            "Bi-LSTM",
        ],
    )
    def test_keeps_identifiers_a_person_types(self, token: str) -> None:
        assert harness.identifier_candidates(f"see {token} here") == [token]


class TestCorruptWord:
    def test_is_deterministic_for_a_seed_and_differs_from_the_word(self) -> None:
        a = harness.corrupt_word("kalman", random.Random("s:typo-1word:kalman"))
        b = harness.corrupt_word("kalman", random.Random("s:typo-1word:kalman"))
        assert a == b
        assert a is not None and a != "kalman"

    def test_keeps_the_length_within_one_and_the_first_letter(self) -> None:
        for seed in range(30):
            damaged = harness.corrupt_word("hochreiter", random.Random(seed))
            assert damaged is not None
            assert abs(len(damaged) - len("hochreiter")) <= 1
            assert damaged[0] == "h"
            assert damaged != "hochreiter"

    def test_refuses_short_or_non_alphabetic_words(self) -> None:
        assert harness.corrupt_word("cat", random.Random(0)) is None
        assert harness.corrupt_word("gpt4o-mini", random.Random(0)) is None

class TestCorruptPhrase:
    def test_damages_exactly_one_of_two_words(self) -> None:
        damaged = harness.corrupt_phrase("kalman filter", random.Random(1))
        assert damaged is not None
        old, new = "kalman filter".split(), damaged.split()
        assert len(new) == 2
        assert sum(a != b for a, b in zip(old, new, strict=True)) == 1

    def test_refuses_when_no_word_is_long_enough(self) -> None:
        assert harness.corrupt_phrase("a to", random.Random(1)) is None


class TestTwoWordCandidates:
    def test_windows_are_adjacent_word_pairs_without_function_word_edges(self) -> None:
        pairs = harness.two_word_candidates("The kalman filter converges to the solution.")
        assert "kalman filter" in pairs
        assert "The kalman" not in pairs
        assert "converges to" not in pairs

    def test_a_hyphen_stays_inside_a_word(self) -> None:
        pairs = harness.two_word_candidates("We study max- imizing well-known results here.")
        assert "well-known results" in pairs
        assert not any(w.startswith("-") or w.endswith("-") for p in pairs for w in p.split())
        assert "max- imizing" not in pairs

    def test_does_not_cross_sentences(self) -> None:
        pairs = harness.two_word_candidates("It ends with kalman. Filter starts here.")
        assert "kalman Filter" not in pairs


class TestNormalizeMangled:
    def test_joins_a_line_break_hyphen(self) -> None:
        raw = "max- imizing the likelihood"
        assert harness.normalize_mangled(raw) == "maximizing the likelihood"

    def test_expands_a_ligature(self) -> None:
        assert harness.normalize_mangled("eﬃcient training") == "efficient training"

    def test_drops_a_soft_hyphen(self) -> None:
        assert harness.normalize_mangled("ef­ficient training") == "efficient training"

    def test_collapses_whitespace_and_newlines(self) -> None:
        assert harness.normalize_mangled("plain  words\nhere") == "plain words here"

    def test_keeps_the_hyphen_for_a_break_it_is_told_is_a_compound(self) -> None:
        raw = "training a physics-\nconstrained model"
        assert harness.normalize_mangled(raw) == "training a physicsconstrained model"
        kept = harness.normalize_mangled(raw, frozenset({("physics", "constrained")}))
        assert kept == "training a physics-constrained model"

    @pytest.mark.parametrize(
        ("raw", "clean"),
        [
            ("with­in the model", "within the model"),
            ("op­ti­miza­tion of large models", "optimization of large models"),
            ("robust opti­\nmization of models", "robust optimization of models"),
            ("ends opti­\n\nNext para", "ends opti Next para"),
        ],
    )
    def test_a_soft_hyphen_is_always_deleted(self, raw: str, clean: str) -> None:
        assert harness.normalize_mangled(raw) == clean
        assert harness.break_joins(raw) == []


class TestBreakJoins:
    def test_lists_each_break_the_normalization_would_join(self) -> None:
        raw = "max- imizing a physics-\nconstrained ef­ficient model"
        assert harness.break_joins(raw) == [("max", "imizing"), ("physics", "constrained")]

    def test_skips_breaks_that_stay_hyphenated_and_ligatures(self) -> None:
        assert harness.break_joins("pre- and post-training eﬃcient") == []


class TestMangledPhraseCandidates:
    def test_returns_the_raw_span_present_in_the_chunk_and_its_clean_form(self) -> None:
        chunk = "We study the problem of max- imizing the likelihood under noise."
        found = harness.mangled_phrase_candidates(chunk)
        assert found
        for raw, clean in found:
            assert raw in chunk  # literally present in the stored text
            assert clean != raw
            assert "- " not in clean
            assert 3 <= len(clean.split()) <= harness.PHRASE_MAX_WORDS
        assert any(clean == "maximizing the likelihood" for _raw, clean in found)

    def test_ligature_and_soft_hyphen_chunks_are_found(self) -> None:
        chunk = "A method for eﬃcient gradient estimation. Also ef­ficient sampling works."
        cleans = {clean for _raw, clean in harness.mangled_phrase_candidates(chunk)}
        assert "efficient gradient estimation" in cleans
        assert "efficient sampling works" in cleans

    def test_ordinary_text_yields_nothing(self) -> None:
        chunk = "A perfectly ordinary sentence about kalman filtering of noisy signals."
        assert harness.mangled_phrase_candidates(chunk) == []

    def test_a_real_compound_with_a_function_word_is_not_joined(self) -> None:
        chunk = "Both pre- and post-training stages matter for the final result here."
        assert harness.mangled_phrase_candidates(chunk) == []

    def test_clean_phrase_has_no_function_word_edge(self) -> None:
        chunk = "of max- imizing the likelihood of"
        for _raw, clean in harness.mangled_phrase_candidates(chunk):
            words = clean.split()
            assert not harness.has_function_word_edge(words)

    def test_raw_span_with_a_newline_is_still_literal(self) -> None:
        chunk = "we are func-\ntion approximation methods today"
        found = harness.mangled_phrase_candidates(chunk)
        assert found
        assert all(raw in chunk for raw, _clean in found)


class TestTitleVariants:
    def test_drop_removes_one_interior_word(self) -> None:
        title = "attention is all you need"
        dropped = harness.drop_title_word(title, random.Random(0))
        assert dropped is not None
        assert len(dropped.split()) == 4
        assert dropped.split()[0] == "attention" and dropped.split()[-1] == "need"

    def test_swap_keeps_the_words_and_changes_the_order(self) -> None:
        title = "deep residual learning for image recognition"
        swapped = harness.swap_title_words(title, random.Random(0))
        assert swapped is not None and swapped != title
        assert sorted(swapped.split()) == sorted(title.split())

    def test_short_titles_are_refused(self) -> None:
        assert harness.drop_title_word("two words", random.Random(0)) is None
        assert harness.swap_title_words("a b", random.Random(0)) is None

    def test_derived_queries_keep_the_gold_and_are_seeded_per_title(self) -> None:
        titles = [
            harness.Query("attention is all you need", "a.pdf", "title"),
            harness.Query("deep residual learning for image recognition", "b.pdf", "title"),
            harness.Query("kalman", "c.pdf", "rare-token"),
        ]
        first = harness.title_variant_queries(titles, 5)
        again = harness.title_variant_queries(list(reversed(titles)), 5)
        assert sorted(map(str, first)) == sorted(map(str, again))
        assert {q.kind for q in first} == {"title-dropped", "title-reordered"}
        assert {q.gold for q in first} <= {"a.pdf", "b.pdf"}


class TestParaphraseFiles:
    def titles(self) -> list["harness.Query"]:
        return [
            harness.Query("attention is all you need", "2017-attention.pdf", "title"),
            harness.Query("deep residual learning for images", "2015-resnet.pdf", "title"),
        ]

    def test_titles_file_has_ids_and_titles_but_no_gold(self) -> None:
        titles_payload, key = harness.paraphrase_files(self.titles())
        blob = json.dumps(titles_payload)
        assert "2017-attention.pdf" not in blob and "pdf" not in blob
        assert [set(item) for item in titles_payload["items"]] == [{"id", "title"}] * 2
        assert key["build_token"] == titles_payload["build_token"]
        assert {i["title"] for i in titles_payload["items"]} == {
            "attention is all you need",
            "deep residual learning for images",
        }
        assert set(key["gold"]) == {i["id"] for i in titles_payload["items"]}
        assert set(key["gold"].values()) == {"2017-attention.pdf", "2015-resnet.pdf"}

    def test_ids_are_stable_and_not_derived_from_the_gold(self) -> None:
        a, _ = harness.paraphrase_files(self.titles())
        b, _ = harness.paraphrase_files(self.titles())
        assert a == b
        assert all(i["id"].startswith("para-") for i in a["items"])

    def test_round_trip_keys_each_paraphrase_to_its_gold(self) -> None:
        titles_payload, key = harness.paraphrase_files(self.titles())
        ids = [i["id"] for i in titles_payload["items"]]
        answers = {
            "build_token": key["build_token"],
            "items": [
                {"id": ids[0], "paraphrase": "a transformer design built on self-attention"},
                {"id": ids[1], "paraphrase": "learning image features with skip connections"},
            ]
        }
        queries, problems = harness.paraphrase_queries(key, titles_payload, answers)
        assert problems == []
        assert [(q.kind, q.gold) for q in queries] == [
            ("paraphrase", "2017-attention.pdf"),
            ("paraphrase", "2015-resnet.pdf"),
        ]
        assert queries[0].query == "a transformer design built on self-attention"

    def test_rejects_unknown_ids_blanks_and_copied_titles(self) -> None:
        titles_payload, key = harness.paraphrase_files(self.titles())
        ids = [i["id"] for i in titles_payload["items"]]
        answers = {
            "build_token": key["build_token"],
            "items": [
                {"id": ids[0], "paraphrase": "  Attention is all you need "},
                {"id": ids[1], "paraphrase": "   "},
                {"id": "para-9999", "paraphrase": "something else"},
            ],
        }
        queries, problems = harness.paraphrase_queries(key, titles_payload, answers)
        assert queries == []
        assert len(problems) == 3

    def test_token_changes_with_any_title(self) -> None:
        a, _ = harness.paraphrase_files(self.titles())
        changed = self.titles()
        changed[1] = harness.Query("deep residual learning for video", "2015-resnet.pdf", "title")
        b, _ = harness.paraphrase_files(changed)
        assert a["build_token"] != b["build_token"]

    def test_refuses_answers_from_another_build_or_with_no_token(self) -> None:
        titles_payload, key = harness.paraphrase_files(self.titles())
        ids = [i["id"] for i in titles_payload["items"]]
        items = [{"id": ids[0], "paraphrase": "self attention only networks"}]
        for answers in (
            {"build_token": "0" * 64, "items": items},
            {"items": items},
            {ids[0]: "self attention only networks"},
            items,
        ):
            with pytest.raises(ValueError, match="build_token|different builds"):
                harness.paraphrase_queries(key, titles_payload, answers)

    def test_refuses_a_key_from_another_build_than_the_titles(self) -> None:
        titles_payload, key = harness.paraphrase_files(self.titles())
        _, other_key = harness.paraphrase_files(self.titles()[:1])
        with pytest.raises(ValueError, match="different builds"):
            harness.paraphrase_queries(
                other_key, titles_payload, {"build_token": key["build_token"], "items": []}
            )


class TestHardKinds:
    def test_new_kinds_flow_through_ablation_without_a_kind_list(self) -> None:
        records = [
            harness.ArmRecord(
                query="q",
                gold="g.pdf",
                kind=kind,
                vector=["g.pdf"],
                lexical=[],
                shipped_lead="vector",
            )
            for kind in harness.HARD_KINDS
        ]
        out = harness.ablation(records, 10)
        assert set(out) == set(harness.HARD_KINDS)
        for rows in out.values():
            assert "vector_only" in rows and "lexical_only" in rows

    def test_a_query_file_with_new_kinds_loads_as_queries(self) -> None:
        payload = {
            "collection": "papers",
            "queries": [asdict(harness.Query("q", "g.pdf", k)) for k in harness.HARD_KINDS],
        }
        assert [harness.Query(**q).kind for q in payload["queries"]] == list(harness.HARD_KINDS)

    def test_default_output_is_outside_the_repo_unless_it_is_the_control_build(self) -> None:
        assert "/.local/share/cementic/eval/" in str(harness.default_output(("identifier-split",)))
        assert harness.default_output(harness.LEGACY_KINDS) == Path("eval/queries.json")
        for kinds, seed in ((("title",), harness.SEED), (harness.LEGACY_KINDS, 7)):
            assert "/.local/share/cementic/eval/" in str(harness.default_output(kinds, seed))

    def test_the_control_file_is_written_only_by_the_control_build(self) -> None:
        control = _ROOT_DIR / "eval" / "queries.json"
        harness.check_output_path(control, harness.LEGACY_KINDS, harness.SEED)
        harness.check_output_path(control, ("title", "phrase", "rare-token"), harness.SEED)
        for kinds, seed in (
            (("typo-1word",), harness.SEED),
            (("title",), harness.SEED),  # a subset of the legacy kinds
            (harness.LEGACY_KINDS, 7),  # the default seed is part of the control
            (harness.LEGACY_KINDS + ("typo-1word",), harness.SEED),
        ):
            with pytest.raises(ValueError, match="control"):
                harness.check_output_path(control, kinds, seed)

    def test_the_control_needs_its_size_and_collection_too(self) -> None:
        # `build -n 20` from the repo root must not replace the 60-per-kind
        # control under its own name, nor a build of another collection.
        control = _ROOT_DIR / "eval" / "queries.json"
        for spec in ({"n": 20}, {"collection": "other"}):
            with pytest.raises(ValueError, match="control"):
                harness.check_output_path(control, harness.LEGACY_KINDS, harness.SEED, **spec)
            assert "/.local/share/cementic/eval/" in str(
                harness.default_output(harness.LEGACY_KINDS, harness.SEED, **spec)
            )
        harness.check_output_path(
            control, harness.LEGACY_KINDS, harness.SEED, n=60, collection="papers"
        )

    def test_build_will_not_overwrite_an_existing_default_set(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # The default A3 file is untracked: a side build overwriting it would
        # lose the paraphrases and the SHA-256 PLAN.md recorded for it.
        from types import SimpleNamespace

        monkeypatch.setattr(harness, "HARD_OUT_DIR", str(tmp_path))
        existing = tmp_path / "hard-queries.json"
        existing.write_text("{}")
        (tmp_path / "hard-queries.paraphrase-key.json").write_text("{}")

        def no_database(*_args: object) -> None:
            raise AssertionError("refused builds must not reach the database")

        monkeypatch.setattr(harness, "guarded_config", no_database)
        args = SimpleNamespace(
            collection="papers", n=2, out=None, kinds="title", seed=harness.SEED
        )
        assert harness.command_build(args) == 1
        assert "-o" in capsys.readouterr().err
        assert existing.read_text() == "{}"
        assert (tmp_path / "hard-queries.paraphrase-key.json").exists()

    def test_any_other_path_inside_the_repo_is_refused(self) -> None:
        for kinds in (harness.LEGACY_KINDS, harness.BUILD_KINDS):
            for path in (
                _ROOT_DIR / "eval" / "hard.json",
                _ROOT_DIR / "hard.json",
                Path("eval/hard.json").resolve(),
            ):
                with pytest.raises(ValueError, match="inside the repository"):
                    harness.check_output_path(path, kinds, harness.SEED)

    def test_paths_outside_the_repo_are_allowed(self, tmp_path: Path) -> None:
        harness.check_output_path(tmp_path / "hard.json", harness.BUILD_KINDS, 7)
        harness.check_output_path(
            Path("~/.local/share/cementic/eval/hard-queries.json"), harness.BUILD_KINDS, 7
        )

    def test_hard_kinds_split_into_unreachable_and_title_recall(self) -> None:
        assert harness.HARD_KINDS == (
            *harness.LEXICALLY_UNREACHABLE_KINDS,
            *harness.TITLE_RECALL_KINDS,
        )
        assert set(harness.LEXICALLY_UNREACHABLE_KINDS) == {
            "identifier-split",
            "typo-1word",
            "typo-2word",
            "phrase-unmatchable",
        }
        assert not set(harness.TITLE_RECALL_KINDS) & set(harness.LEXICALLY_UNREACHABLE_KINDS)

    def test_kinds_argument_expands_hard_and_rejects_unknown(self) -> None:
        assert "typo-2word" in harness.parse_kinds("hard")
        assert harness.parse_kinds("title,phrase") == ("title", "phrase")
        with pytest.raises(ValueError):
            harness.parse_kinds("nonsense")


class TestWriteQuerySet:
    def test_sha_and_counts_are_reported_and_the_file_is_reproducible(self, tmp_path: Path) -> None:
        queries = [
            harness.Query("a b", "g.pdf", "typo-2word"),
            harness.Query("c", "h.pdf", "typo-1word"),
        ]
        one = harness.write_query_set(tmp_path / "one.json", "papers", 7, queries)
        two = harness.write_query_set(tmp_path / "two.json", "papers", 7, queries)
        assert one["sha256"] == two["sha256"]
        assert one["counts"] == {"typo-1word": 1, "typo-2word": 1}
        assert one["seed"] == 7
        assert json.loads((tmp_path / "one.json").read_text())["seed"] == 7


# --------------------------------------------------------------------------
# `build` end to end over an in-memory stand-in for the database
# --------------------------------------------------------------------------
#
# The scratch-Postgres test (tests/integration/test_retrieval_quality_build_pg.py)
# is the real check of the SQL. This stand-in exists so the Python around the
# SQL -- argument handling, the draw, the files and the report -- is exercised
# in the sandbox, where Postgres is unreachable. Its full-text match is a crude
# lowercase word-set AND with no stemming, which is enough for words that are
# either present verbatim or absent.

import re as _re  # noqa: E402

FAKE_CORPUS = {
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
}


#: A few of the English text configuration's stop words, enough for the phrases here.
FAKE_STOPWORDS = {"the", "of", "a", "an", "and", "to", "in", "for", "we", "under", "is"}


def _words(value: str) -> set[str]:
    return set(_re.findall(r"[^\W_]+", value.lower()))


def _compounds(value: str) -> set[str]:
    return set(_re.findall(r"[^\W_]+(?:-[^\W_]+)+", value.lower()))


class FakeResult:
    def __init__(self, rows: list[tuple]) -> None:
        self.rows = rows

    def fetchall(self) -> list[tuple]:
        return self.rows

    def scalar(self):
        return self.rows[0][0] if self.rows else None


class FakeConnection:
    """Answers exactly the statements the A3 builders issue."""

    def __init__(self) -> None:
        self.docs = {
            i: (f"/docs/{name}", chunks) for i, (name, chunks) in enumerate(FAKE_CORPUS.items(), 1)
        }

    def __enter__(self) -> "FakeConnection":
        return self

    def __exit__(self, *exc) -> None:
        return None

    def _matches(self, chunk: str, query: str) -> bool:
        # Like Postgres's parser, a hyphenated word is also a token of its own,
        # so `physics-constrained` is not matched by the words spelled apart.
        wanted = _words(query) | _compounds(query)
        return bool(wanted) and wanted <= _words(chunk) | _compounds(chunk)

    def execute(self, statement, params: dict | None = None) -> FakeResult:
        sql, p = str(statement), params or {}
        if "unnest(to_tsvector" in sql:
            seen = dict.fromkeys(sorted(_words(p["q"]) - FAKE_STOPWORDS))
            return FakeResult([(w,) for w in seen])
        if "CAST(:tsq AS tsquery)" in sql:
            groups = [_re.findall(r"'((?:[^']|'')*)'", g) for g in p["tsq"].split(" | ")]
            chunks = self.docs[p["d"]][1]
            return FakeResult(
                [(any(any(set(g) <= _words(c) for g in groups) for c in chunks),)]
            )
        if "from source_documents" in sql and "select id, source_path" in sql:
            return FakeResult([(i, path) for i, (path, _c) in self.docs.items()])
        if sql.startswith("select exists"):
            chunks = self.docs[p["d"]][1]
            return FakeResult([(any(self._matches(c, p["q"]) for c in chunks),)])
        if sql.startswith("select document_id from ("):
            hits = [
                (i,)
                for i, (_path, chunks) in self.docs.items()
                for c in chunks
                if self._matches(c, p["q"])
            ]
            return FakeResult(hits[: p["lim"]])
        if "~ :pat" in sql:
            pattern = p["pat"].replace("[[:alpha:]]", r"[^\W\d_]").replace("[[:space:]]", r"\s")
            chunks = self.docs[p["d"]][1][2 : 2 + p["scan"]]
            return FakeResult([(c,) for c in chunks if _re.search(pattern, c)][:10])
        if "order by chunk_index" in sql and "limit :n" in sql:
            chunks = self.docs[p["d"]][1]
            return FakeResult([(c,) for c in chunks[p["o"] : p["o"] + p["n"]]])
        raise AssertionError(f"unexpected statement: {sql}")


class FakeEngine:
    def connect(self) -> FakeConnection:
        return FakeConnection()


FROG = 2  # the "efficient locomotion" document in FAKE_CORPUS
QUIXOTIC = 1  # the "max- imizing" document in FAKE_CORPUS


class TestResolveBreakJoins:
    """A break is joined or kept hyphenated by what other documents spell."""

    def with_chunks(self, *chunks: str) -> FakeConnection:
        conn = FakeConnection()
        conn.docs[9] = ("/docs/other.pdf", list(chunks))
        return conn

    def test_joins_when_only_the_joined_word_is_attested_elsewhere(self) -> None:
        conn = FakeConnection()  # the weather document spells `Maximizing`
        assert harness.resolve_break_joins(conn, "max- imizing the likelihood", QUIXOTIC) == (
            frozenset()
        )

    def test_keeps_the_hyphen_when_only_the_compound_is_attested(self) -> None:
        conn = self.with_chunks("A physics-constrained solver.")
        raw = "training a physics-\nconstrained model"
        compounds = harness.resolve_break_joins(conn, raw, QUIXOTIC)
        assert compounds == frozenset({("physics", "constrained")})
        assert harness.normalize_mangled(raw, compounds) == "training a physics-constrained model"

    def test_refuses_when_both_forms_are_attested(self) -> None:
        conn = self.with_chunks("Co-operation and cooperation both occur.")
        assert harness.resolve_break_joins(conn, "close co- operation here", QUIXOTIC) is None

    def test_refuses_when_neither_form_is_attested(self) -> None:
        conn = FakeConnection()
        assert harness.resolve_break_joins(conn, "a quasi- zorblike field", QUIXOTIC) is None

    def test_the_gold_document_itself_does_not_attest(self) -> None:
        conn = FakeConnection()
        path, chunks = conn.docs[QUIXOTIC]
        conn.docs[QUIXOTIC] = (path, [*chunks, "A quasi-zorblike field recurs."])
        assert harness.resolve_break_joins(conn, "a quasi- zorblike field", QUIXOTIC) is None
        assert harness.resolve_break_joins(
            self.with_chunks("A quasi-zorblike field."), "a quasi- zorblike field", QUIXOTIC
        ) == frozenset({("quasi", "zorblike")})

    def test_words_spelled_apart_do_not_attest_the_compound(self) -> None:
        conn = self.with_chunks("Physics constrained by symmetry.")
        assert harness.resolve_break_joins(conn, "a physics-\nconstrained model", QUIXOTIC) is None

    def test_a_ligature_only_span_needs_no_lookup(self) -> None:
        assert harness.resolve_break_joins(FakeConnection(), "eﬃcient model", FROG) == frozenset()


class TestLexicalArmCanReach:
    """The lexical arm reaches a document by the exact AND or by the typo fallback."""

    def test_a_phrase_with_one_mangled_word_is_reached_by_the_relaxed_form(self) -> None:
        conn = FakeConnection()
        phrase = "novel efficient locomotion model"
        assert not harness.matches_document(conn, phrase, FROG)
        assert harness.lexical_arm_can_reach(conn, phrase, FROG)

    def test_two_terms_need_both_so_the_relaxed_form_adds_nothing(self) -> None:
        conn = FakeConnection()
        assert not harness.lexical_arm_can_reach(conn, "efficient locomotion", FROG)
        assert harness.lexical_arm_can_reach(conn, "novel locomotion", FROG)

    def test_one_term_is_exact_or_nothing(self) -> None:
        conn = FakeConnection()
        assert not harness.lexical_arm_can_reach(conn, "efficient", FROG)
        assert harness.lexical_arm_can_reach(conn, "locomotion", FROG)

    def test_a_query_past_the_fallback_term_cap_is_exact_only(self) -> None:
        conn = FakeConnection()
        long_query = "novel locomotion model efficient aa bb cc dd ee"
        lexemes = sorted(_words(long_query))
        assert harness.relaxed_tsquery(lexemes, harness.RELAXED_TERM_SHARE) is None
        assert not harness.lexical_arm_can_reach(conn, long_query, FROG)

    def test_unmatchable_phrases_the_fallback_would_reach_are_not_drawn(self) -> None:
        conn = FakeConnection()
        docs = [(FROG, "/docs/" + list(FAKE_CORPUS)[1])]
        assert harness.build_unmatchable_set(conn, docs, 2) == []


class RecordingConnection:
    """Records each statement and answers with no rows."""

    def __init__(self) -> None:
        self.statements: list[str] = []

    def execute(self, statement, params: dict | None = None) -> FakeResult:
        self.statements.append(" ".join(str(statement).split()))
        return FakeResult([])


class TestDrawQueriesHaveATotalOrder:
    """`chunk_index` repeats within a document that holds two revisions' chunks."""

    def draws(self) -> list[str]:
        conn = RecordingConnection()
        docs = [(1, "/docs/a.pdf")]
        harness.build_rare_token_set(conn, docs, 1)
        harness.build_phrase_set(conn, docs, 1)
        harness.document_chunks(conn, 1)
        harness.build_unmatchable_set(conn, docs, 1)
        return [s for s in conn.statements if "limit" in s]

    def test_every_limited_draw_ends_its_order_on_the_chunk_id(self) -> None:
        draws = self.draws()
        assert len(draws) == 4
        for sql in draws:
            assert "order by chunk_index, id" in sql, sql

    def test_the_unmatchable_draw_orders_its_outer_limit_too(self) -> None:
        sql = next(s for s in self.draws() if "~ :pat" in s)
        assert sql.split("~ :pat")[1].strip().startswith("order by chunk_index, id limit 10")


class TestQueryFilePathsExpandTilde:
    """`-q` defaults to a `~/.local/...` path, which the shell does not expand in a default."""

    @pytest.mark.parametrize("command", ["score", "arms", "ties", "explain", "fuzzy", "perturb"])
    def test_every_command_that_reads_q_expands_the_tilde(
        self, command, tmp_path, monkeypatch
    ) -> None:
        from types import SimpleNamespace

        class ReachedError(Exception):
            """Raised once the query file has been read."""

        def stop(*_a, **_k):
            raise ReachedError

        monkeypatch.setenv("HOME", str(tmp_path))
        (tmp_path / "q.json").write_text(
            json.dumps({"collection": "papers", "queries": []})
        )
        monkeypatch.setattr(harness, "guarded_config", stop)
        args = SimpleNamespace(
            queries="~/q.json",
            sample=None,
            kinds="phrase",
            no_trigram=True,
            estimate_only=False,
            ranks_out=None,
            lexical_pool=None,
            out=str(tmp_path / "out.json"),
        )
        fn = getattr(harness, f"command_{command}")
        if command == "perturb":
            assert fn(args) == 1  # read the file, found no phrase queries to derive from
        else:
            with pytest.raises(ReachedError):
                fn(args)


class TestBuildOverFakeDatabase:
    KINDS = "hard"

    def build(self, tmp_path, monkeypatch, seed: int = 11, out: str = "hard.json"):
        from types import SimpleNamespace

        fake = SimpleNamespace(database=SimpleNamespace(url="fake"))
        monkeypatch.setattr(harness, "get_config", lambda: fake)
        # The read-only guard rewrites a real URL; the engine here is a
        # stand-in, so the stub returns a distinct "guarded" config, and the
        # engine refuses any other URL: build must call the guard AND use what
        # it returns.
        guarded = SimpleNamespace(database=SimpleNamespace(url="guarded"))
        monkeypatch.setattr(harness, "guarded_config", lambda config=None: guarded)

        def get_engine(url: str) -> FakeEngine:
            assert url == "guarded", "build must open its connection through the read-only guard"
            return FakeEngine()

        monkeypatch.setattr(harness, "get_engine", get_engine)
        args = SimpleNamespace(
            collection="papers", n=2, out=str(tmp_path / out), kinds=self.KINDS, seed=seed
        )
        assert harness.command_build(args) == 0
        return tmp_path / out

    def test_every_a3_kind_is_emitted_with_the_right_gold(self, tmp_path, monkeypatch) -> None:
        out = self.build(tmp_path, monkeypatch)
        queries = [harness.Query(**q) for q in json.loads(out.read_text())["queries"]]
        kinds = {q.kind for q in queries}
        assert kinds == set(harness.HARD_KINDS) - {"paraphrase"} | {"title"}
        quixoti = "2021-zorbulating-gradient-quixotic-networks.pdf"
        assert [q.query for q in queries if q.kind == "identifier-split"] == ["quixoti ngp"]
        assert all(q.gold == quixoti for q in queries if q.kind == "identifier-split")
        unmatchable = [q for q in queries if q.kind == "phrase-unmatchable"]
        assert any("maximizing" in q.query and q.gold == quixoti for q in unmatchable)
        assert all(
            q.gold.endswith(".pdf") and len(q.query.split()) == 2
            for q in queries
            if q.kind == "typo-2word"
        )

    def test_typo_and_identifier_queries_are_not_matches_for_their_gold(
        self, tmp_path, monkeypatch
    ) -> None:
        out = self.build(tmp_path, monkeypatch)
        conn = FakeConnection()
        by_gold = {path.rsplit("/", 1)[-1]: i for i, (path, _c) in conn.docs.items()}
        not_matches = {"identifier-split", "typo-1word", "typo-2word", "phrase-unmatchable"}
        for raw in json.loads(out.read_text())["queries"]:
            if raw["kind"] in not_matches:
                gold_id = by_gold[raw["gold"]]
                assert not harness.lexical_arm_can_reach(conn, raw["query"], gold_id), raw

    def test_same_seed_same_bytes_and_a_report_with_sha_seed_counts(
        self, tmp_path, monkeypatch, capsys
    ) -> None:
        one = self.build(tmp_path, monkeypatch, out="one.json")
        report = capsys.readouterr().out
        two = self.build(tmp_path, monkeypatch, out="two.json")
        assert one.read_bytes() == two.read_bytes()
        import hashlib

        assert hashlib.sha256(one.read_bytes()).hexdigest() in report
        assert "seed    11" in report
        assert "identifier-split: 1" in report

    def test_writes_a_titles_only_blind_input_beside_the_set(self, tmp_path, monkeypatch) -> None:
        out = self.build(tmp_path, monkeypatch)
        titles_path, key_path = harness.paraphrase_paths(out)
        blob = titles_path.read_text()
        assert ".pdf" not in blob and "docs/" not in blob
        assert set(json.loads(key_path.read_text())["gold"].values()) <= set(FAKE_CORPUS)

    def test_paraphrase_command_adds_the_kind_keyed_to_gold(self, tmp_path, monkeypatch) -> None:
        from types import SimpleNamespace

        out = self.build(tmp_path, monkeypatch)
        titles_path, key_path = harness.paraphrase_paths(out)
        first = json.loads(titles_path.read_text())["items"][0]["id"]
        key = json.loads(key_path.read_text())["gold"]
        token = json.loads(key_path.read_text())["build_token"]
        answers = tmp_path / "answers.json"
        item = {"id": first, "paraphrase": "a quite different wording"}
        answers.write_text(json.dumps({"build_token": token, "items": [item]}))
        args = SimpleNamespace(queries=str(out), answers=str(answers), titles=None, key=None)
        assert harness.command_paraphrase(args) == 0
        assert harness.command_paraphrase(args) == 0  # idempotent
        added = [q for q in json.loads(out.read_text())["queries"] if q["kind"] == "paraphrase"]
        expected = {"query": "a quite different wording", "gold": key[first], "kind": "paraphrase"}
        assert added == [expected]

    def test_paraphrase_command_refuses_answers_from_another_build(
        self, tmp_path, monkeypatch, capsys
    ) -> None:
        from types import SimpleNamespace

        out = self.build(tmp_path, monkeypatch)
        titles_path, _key = harness.paraphrase_paths(out)
        first = json.loads(titles_path.read_text())["items"][0]["id"]
        before = out.read_bytes()
        answers = tmp_path / "answers.json"
        answers.write_text(
            json.dumps(
                {"build_token": "stale", "items": [{"id": first, "paraphrase": "another wording"}]}
            )
        )
        args = SimpleNamespace(queries=str(out), answers=str(answers), titles=None, key=None)
        assert harness.command_paraphrase(args) == 1
        assert "build_token" in capsys.readouterr().err
        assert out.read_bytes() == before

    def test_a_build_without_paraphrase_removes_stale_titles_and_key(
        self, tmp_path, monkeypatch
    ) -> None:
        out = self.build(tmp_path, monkeypatch)
        titles_path, key_path = harness.paraphrase_paths(out)
        assert titles_path.exists() and key_path.exists()
        self.KINDS = "title,typo-1word"
        self.build(tmp_path, monkeypatch)
        assert not titles_path.exists() and not key_path.exists()

    @pytest.mark.parametrize(
        ("out", "kinds", "seed", "message"),
        [
            ("eval/queries.json", "typo-1word", 1, "control"),
            ("eval/queries.json", "title", harness.SEED, "control"),
            ("eval/queries.json", "rare-token,title,phrase", 7, "control"),
            ("eval/hard.json", "hard", harness.SEED, "inside the repository"),
            ("eval/hard.json", "rare-token,title,phrase", harness.SEED, "inside the repository"),
        ],
    )
    def test_build_refuses_repo_paths_before_touching_the_database(
        self, out, kinds, seed, message, capsys
    ) -> None:
        from types import SimpleNamespace

        args = SimpleNamespace(
            collection="papers", n=2, out=str(_ROOT_DIR / out), kinds=kinds, seed=seed
        )
        assert harness.command_build(args) == 1
        assert message in capsys.readouterr().err
