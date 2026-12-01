#!/usr/bin/env python
"""Retrieval quality of the active revision, scored on synthetic known-item queries.

The harness PLAN.md's "Execution order — retrieval quality and the rebuild it
rides" calls Phase 0. It exists so that a change to the ranker, the chunker or
the embedding model can be scored rather than argued about, and so the score
survives the rebuild that produced it.

Three commands, because they cost different things and only the two that write
are allowed to move the query set:

    build     Draw query sets from the corpus and write them to a JSON file.
              Thousands of document-frequency queries; minutes. Run once.
    perturb   Derive imperfectly-recalled variants of the phrase set and add
              them to that file. Pure rewrite, no corpus, no model; instant.
    paraphrase
              Add a blind agent's title paraphrases to a query file, keyed to
              their gold. `build --kinds ...,paraphrase` writes the titles-only
              input that agent sees. Pure rewrite; instant.
    score     Read that file, run each query through the real search path, and
              print recall@1 / recall@10 / MRR per set. Needs the embedding
              server; seconds per query.
    ties      How often `ts_rank` ties among a query's lexical matches (D10's
              settle-first count), per query kind. Read-only SQL; no model.
    explain   EXPLAIN (ANALYZE, BUFFERS) of the shipped lexical query against
              the scope-filtered one (C7), to show whether GIN access survives.
    pair      Paired sign test of two `score --ranks-out` files, per kind.
              Pure; no database.
    arms      Fetch both arms' pre-fusion candidates for every query, plus the
              shipped rank-1 decision, and cache them outside the repo. Same
              database cost as `score`; run once per revision.
    ablate    Score rank-1 policies against that cache: shipped routing, plain
              fusion, each arm always leading, and the per-query oracle; plus
              the A5 leading-arm tie-break rows and their paired comparison
              against the untied policies. Pure; no database, seconds.
    compare-models
              Embedding models head to head on one body-text span per paper,
              each at 320- and 1300-token chunks, with the stored index as the
              control. Starts one llama-server per model; hours, resumable.
    riders    The chunking riders 2b, 2c and 2e applied to the same spans and
              embedded with v2-moe, scored per document against fresh v2-moe.
              Needs `compare-models` to have run; one llama-server, minutes.
    fuzzy     Two lexical fallbacks for typo'd queries (pg_trgm, a relaxed
              full-text match) scored against the live database on the phrase
              sets. The trigram arms are refused (they need CREATE EXTENSION,
              and every connection is read-only): use --no-trigram.

Splitting them is the point. A judgment re-derived on every run is not a
judgment, it is a coin flip with a seed -- so `build`'s output is checked into
git and `score` never writes to it. Comparing two systems means running `score`
twice against the *same* file, including across a re-index. `perturb` writes,
but only ever appends its own derived kinds and regenerates them in place, so
the sets `build` drew stay byte-identical.

Judgments are mechanical. Nobody hand-labels anything: each query is drawn from
a document that is by construction the answer, which is what makes the gold
label free and the query set re-buildable on a different corpus.

Usage:
    uv run python scripts/measure_retrieval_quality.py build -o eval/queries.json
    uv run python scripts/measure_retrieval_quality.py perturb -q eval/queries.json
    uv run python scripts/measure_retrieval_quality.py build --kinds hard,paraphrase
    uv run python scripts/measure_retrieval_quality.py paraphrase --answers answers.json
    uv run python scripts/measure_retrieval_quality.py score -q eval/queries.json
    uv run python scripts/measure_retrieval_quality.py score -q Q --variant scoped-lexical \
        --ranks-out ~/.local/share/cementic/eval/ranks-scoped.json
    uv run python scripts/measure_retrieval_quality.py pair BASELINE.json VARIANT.json
    uv run python scripts/measure_retrieval_quality.py ties -q Q --sample 50
    uv run python scripts/measure_retrieval_quality.py explain -q Q
    uv run python scripts/measure_retrieval_quality.py arms -q eval/queries.json
    uv run python scripts/measure_retrieval_quality.py ablate
    uv run python scripts/measure_retrieval_quality.py compare-models
    uv run python scripts/measure_retrieval_quality.py riders
    uv run python scripts/measure_retrieval_quality.py fuzzy

Every live connection is opened with `default_transaction_read_only` on, so
Postgres refuses writes (`guarded_config`).

The database is not reachable from an agent sandbox; run these unsandboxed.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import random
import re
import subprocess
import sys
import time
import unicodedata
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from pydantic import SecretStr
from sqlalchemy import Connection, text
from sqlalchemy.engine import URL

import cementic.search as search_module
from cementic.chunk import chunk_text, tokenizer
from cementic.config import Config, get_config
from cementic.db import LEXICAL_TEXT_CONFIG, get_engine
from cementic.embedding_text import (
    format_document_text_for_model,
    format_query_text_for_model,
)
from cementic.hybrid import RRF_K, combine, reciprocal_rank_fusion
from cementic.search import (
    RELAXED_TERM_SHARE,
    Searcher,
    arm_fetch_limit,
    quote_lexeme,
    relaxed_tsquery,
    split_arms,
)
from cementic.storage import read_extracted_text
from cementic.vector_store import lexical_sql, vector_table_name

#: Default ranking depth requested from search. Matches
#: `search.MAX_SEARCH_RESULTS`, so recall@10 and MRR are measured over the
#: deepest list the CLI can return.
#:
#: **This is not what `cementic search` does by default, and the gap is not
#: cosmetic (found 2026-09-19).** `search()` passes `top_k` straight through as
#: the per-arm fetch limit for both arms *and* into `query_tuning_statements`,
#: so it sets ANN effort as well as list length. The CLI defaults to 10
#: (`cli.py:965`). Scoring at 50 therefore measures a system that over-fetches
#: 5x relative to the shipped default -- which is exactly the change Phase 1
#: step 1 proposes, already switched on. Use `--depth 10` for the shipped
#: configuration and `--depth 50` for the over-fetched one; the number is
#: printed with every table because the two are not comparable.
DEFAULT_DEPTH = 50

#: Depth `cementic search` uses unless asked otherwise (`cli.py:965`).
PRODUCTION_DEPTH = 10

#: Fixed so `build` is reproducible. Changing it draws a different query set,
#: which makes the scores incomparable with every earlier run -- that is what
#: the checked-in JSON exists to prevent.
SEED = 20260918

#: Identifier shape for the rare-token set: capitalised, >= 3 characters.
#: Deliberately loose; the document-frequency filter is what makes a query
#: well-posed, not this regex.
TOKEN_RE = re.compile(r"\b[A-Z][A-Za-z]{2,}\b")

#: Sentence-initial capitals make ordinary words look like identifiers. Carried
#: over from notes/probe_hybrid_retrieval.py, where they were the ones that
#: survived the shape filter often enough to matter.
STOPWORDS = {
    "The", "This", "That", "These", "Those", "There", "Then", "They", "Their",
    "We", "Our", "It", "Its", "In", "For", "And", "But", "Not", "All", "One",
    "Two", "Table", "Figure", "Section", "Appendix", "However", "Since", "Thus",
    "Here", "When", "While", "With", "From", "Given", "Let", "Note", "See",
}

#: A query matching more *documents* than this is not a known-item query: the
#: gold document is one right answer among many, so recall@1 punishes a system
#: for returning a different legitimate match and measures noise.
#:
#: Measured 2026-09-18, which is why it is 5 and not 20. At a gate of 20 the
#: accepted rare-token queries had a median of 7 matching documents and 34 of
#: 60 matched more than 5. Carried over from
#: notes/probe_hybrid_retrieval.py, whose rare set used the same bound.
MAX_MATCHING_DOCUMENTS = 5

#: Chunk rows read when counting distinct matching documents. Generous enough
#: that the distinct count is exact for anything near the gate, capped so a
#: common term does not walk its whole posting list.
MATCH_PROBE_ROWS = 100

#: Word count bounds for a phrase query. Below three words it is a token query
#: (set A already covers those); above six it is effectively a quotation and
#: any lexical index finds it.
PHRASE_MIN_WORDS = 3
PHRASE_MAX_WORDS = 6

#: Words a phrase query may contain but must not begin or end with. A window
#: that starts on "the" or ends on "and" is a fragment, not something anyone
#: types. Only the edges are checked: dropping these from the middle is what
#: produced "function enable planning emerge while training" -- a real sentence
#: with its short words deleted, which measures nothing a user would ask for.
FUNCTION_WORDS = frozenset(
    """a an the and or but of in on at to for with from by as is are was were be been being
    this that these those it its we our their they he she his her which who whom whose what
    have has had do does did not no nor so if then than there here between among over under
    above below into onto up down out off again further more most other some such only own
    same too very can will just should now""".split()
)

#: Seed for the perturbed sets. Separate from SEED because `perturb` derives
#: from an existing query file rather than from the corpus, so it must stay
#: reproducible even when the corpus has moved under it.
PERTURB_SEED = 20260918

#: Shortest word `transpose_characters` will damage. Below four characters a
#: transposition is as likely to produce another real word as a typo.
TYPO_MIN_WORD = 4

#: The kinds `perturb` writes, derived from the `phrase` set. Listed so the
#: command can drop and regenerate its own output: running it twice must not
#: perturb the perturbations.
PERTURBED_KINDS = ("phrase-reordered", "phrase-dropped", "phrase-typo")

#: Kinds `build` drew before A3: gold is an exact full-text match by construction.
LEGACY_KINDS = ("rare-token", "title", "phrase")

#: A3 kinds whose gold the shipped lexical arm cannot return: `build` checks
#: `lexical_arm_can_reach` is False for each, so neither the exact match nor the
#: typo fallback's relaxed one finds the gold.
LEXICALLY_UNREACHABLE_KINDS = (
    "identifier-split",
    "typo-1word",
    "typo-2word",
    "phrase-unmatchable",
)

#: A3 kinds measuring title recall under imperfect recall. Not lexically
#: filtered: `plainto_tsquery` ignores word order, so `title-reordered` has the
#: same lexical arm as `title`, and a title with a word dropped or a paraphrase
#: can still match the gold. `paraphrase` is never drawn here: `build` writes
#: the titles-only input for the blind agent and `paraphrase` reads its answers.
TITLE_RECALL_KINDS = ("title-dropped", "title-reordered", "paraphrase")

#: Every A3 kind: the lexically unreachable ones, then the title-recall ones.
HARD_KINDS = LEXICALLY_UNREACHABLE_KINDS + TITLE_RECALL_KINDS
BUILD_KINDS = LEGACY_KINDS + HARD_KINDS

#: Default home of the A3 sets: outside the repo, which is public
#: (decision 2026-11-26, "Outside the repo").
HARD_OUT_DIR = "~/.local/share/cementic/eval"

#: Chunks read per document for identifiers (anywhere in the paper, so more
#: than the phrase set's six) and for mangled spans (the SQL prefilter scans
#: this many after the first two).
IDENTIFIER_CHUNKS = 40
MANGLE_SCAN_CHUNKS = 60


#: Where `arms` caches candidate lists. Outside the repo on purpose: it holds
#: filenames from a private library, and it is regenerable from the query file
#: in minutes.
DEFAULT_ARMS_CACHE = "~/.cache/cementic-lead-arms.json"

#: Rank-1 policies `ablate` scores, in the order printed. The first group fuses
#: the same two arm lists and differs only in who owns position one; the second
#: group is one arm alone, which is the baseline any fusion has to beat.
#:
#:   shipped  `Searcher.lexical_should_lead`, recorded per query by `arms`.
#:   none     plain reciprocal rank fusion, nobody routed -- the configuration
#:            Phase 1 step 2 proposes deleting `lead` down to.
#:   vector   the vector arm always leads.
#:   lexical  the lexical arm always leads.
#:   vector_only   the vector arm alone: plain pgvector top-k, no fusion.
#:   lexical_only  the full-text arm alone: Postgres ranking, no vectors.
#:   oracle   whichever of vector-lead and lexical-lead ranks gold higher, per
#:            query. Not a system: the ceiling any rank-1 routing rule over these
#:            two arms can reach, and so the most that tuning `lead` could buy.
#:
#: A5 rows (2026-11-30), appended after the rows above: each fuses exactly as
#: its untied counterpart does, except that exact score ties go to the leading
#: arm's rank instead of the vector arm's (`combine` sorts a vector-first dict,
#: so today a tie falls to the vector arm whoever leads).
#:
#:   shipped_lead_tiebreak  `shipped` routing plus the tie-break: the row the
#:                          pre-registered A5 rule is read from.
#:   lexical_lead_tiebreak  `lexical` plus the tie-break.
#:   vector_lead_tiebreak   `vector` plus the tie-break; equal to `vector` by
#:                          construction, kept as the probe's control row.
#:
#: `ablate` pairs each against its untied counterpart (`TIEBREAK_BASE`).
#:
#: The single-arm rows were added 2026-11-17: every policy was a fusion, so the
#: project's central claim -- hybrid beats vector-only -- had no row that could
#: test it, and `paired`/`sign_test` were never applied across the boundary.
POLICIES = (
    "shipped",
    "none",
    "vector",
    "lexical",
    "vector_only",
    "lexical_only",
    "oracle",
    "shipped_lead_tiebreak",
    "lexical_lead_tiebreak",
    "vector_lead_tiebreak",
)

#: Each A5 policy and the policy it differs from only in tie order.
TIEBREAK_BASE = {
    "shipped_lead_tiebreak": "shipped",
    "lexical_lead_tiebreak": "lexical",
    "vector_lead_tiebreak": "vector",
}

#: Where `compare-models` keeps its sample, per-model vectors and server logs.
#: Outside the repo for the same reason as the arms cache, and so a run that
#: dies after three models resumes at the fourth.
COMPARE_DIR = "~/.cache/cementic-model-compare"

#: Papers in the comparison. 500 rather than the v1.5 run's 1,000 because each
#: now contributes a whole span at two granularities, about 5M model tokens per
#: candidate; a paired sign test over 500 still resolves the v1.5 run's effect
#: size at p < 1e-4.
COMPARE_DOCUMENTS = 500

#: The stored chunking, which the span is laid out in. Must match the active
#: revision's chunk profile, or the stored vectors describe different text;
#: `compare_sample` checks the first span chunk of every paper against a
#: re-chunk of its artifact and refuses the run if many disagree.
STORED_CHUNK_SIZE = 320
STORED_CHUNK_OVERLAP = 80

#: Stored chunks skipped at the front of each paper, then taken as the span.
#: The title is one of the queries and sits verbatim on the title page, which
#: turned title-to-body into string matching in the v1.5 run (both models
#: scored a perfect recall@1 with those chunks in, measured).
SPAN_SKIP_CHUNKS = 2
SPAN_CHUNKS = 8

#: The long granularity: about what a 2,048-token window holds after the
#: model-token / tiktoken ratio, per the v1.5 analysis in PLAN.md. Overlap
#: keeps the stored ratio of one quarter.
LONG_CHUNK_SIZE = 1300
LONG_CHUNK_OVERLAP = 325

#: Instruction for the instruction-tuned models' queries. One fixed string for
#: every query kind, because production would ship one; tuning it per kind
#: would score a configuration nobody runs. It is the models' own default.
QWEN_INSTRUCTION = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\n"
    "Query: "
)


@dataclass(frozen=True)
class ModelSpec:
    """How to serve and prompt one embedding model."""

    name: str
    gguf: str
    ctx: int
    pooling: str
    query_prefix: str = ""
    document_prefix: str = ""
    #: Nomic models take their prefixes from cementic's own policy, so this
    #: harness scores exactly the strings production embeds.
    nomic: bool = False


#: The candidates, keyed by the name results are reported under. The GGUFs
#: append their own end-of-text token (checked 2026-09-24 via /tokenize), so
#: no prefix here adds one.
MODELS: dict[str, ModelSpec] = {
    spec.name: spec
    for spec in (
        ModelSpec("v2-moe", "nomic-embed-text-v2-moe.Q8_0.gguf", 512, "mean", nomic=True),
        ModelSpec(
            "qwen3-0.6b", "Qwen3-Embedding-0.6B-Q8_0.gguf", 4096, "last",
            query_prefix=QWEN_INSTRUCTION,
        ),
        ModelSpec(
            "harrier-0.6b", "harrier-oss-v1-0.6b.Q8_0.gguf", 4096, "last",
            query_prefix=QWEN_INSTRUCTION,
        ),
        ModelSpec(
            "gemma-300m", "embeddinggemma-300M-Q8_0.gguf", 2048, "mean",
            query_prefix="task: search result | query: ",
            document_prefix="title: none | text: ",
        ),
    )
}

#: The model the stored index was built with. Its fresh 320 arm is the noise
#: floor: same model, same text, only the batch composition differs.
BASELINE_MODEL = "v2-moe"


@dataclass(frozen=True)
class Query:
    """One scored query and the filename of the document that answers it."""

    query: str
    gold: str
    kind: str


# --------------------------------------------------------------------------
# Pure functions
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmRecord:
    """One query's pre-fusion candidates, as document keys in arm order."""

    query: str
    gold: str
    kind: str
    vector: list[str]
    lexical: list[str]
    shipped_lead: str


def document_key(source_path: str) -> str:
    """Filename identifying a document, for storage and comparison (pure).

    Deliberately not the stored `source_path`. That is an absolute path inside
    a home directory, and this file is checked into git: it would publish a
    username, a machine's directory layout and the contents of a private
    library. The filename identifies the document just as well for scoring and
    keeps the query set readable -- which is what caught two defects in the
    phrase set on 2026-09-18, and a hash would not have.

    Assumes filenames are unique within a collection. `build` checks that and
    refuses to write a set where they are not, rather than scoring a gold label
    that matches two documents.
    """
    return source_path.rsplit("/", 1)[-1]


def metrics(ranked: list[str], gold: str) -> tuple[int, int, float]:
    """(recall@1, recall@10, reciprocal rank) for one query (pure)."""
    try:
        rank = ranked.index(gold) + 1
    except ValueError:
        return 0, 0, 0.0
    return int(rank == 1), int(rank <= 10), 1.0 / rank


def deduplicate(paths: list[str]) -> list[str]:
    """Drop repeats, keeping first position (pure).

    Search returns one row per chunk; a document is represented by its
    best-ranked chunk. Mirrors `hybrid.deduplicate`, not imported from it,
    because this harness must keep scoring a revision whose ranking code has
    since changed.
    """
    seen: set[str] = set()
    ordered: list[str] = []
    for path in paths:
        if path not in seen:
            seen.add(path)
            ordered.append(path)
    return ordered


def title_from_path(source_path: str) -> str:
    """Filename stem as a natural-language title (pure).

    Strips a leading year prefix and turns separators into spaces, so
    ``2019-attention-is-all-you-need.pdf`` becomes ``attention is all you
    need``. Derived from the path rather than the text because a PDF's own
    title metadata is missing or wrong often enough to need judging, and
    judging is what this harness refuses to do.
    """
    stem = source_path.rsplit("/", 1)[-1].removesuffix(".pdf")
    return re.sub(r"^\d{4}-", "", stem).replace("-", " ").replace("_", " ").strip()


def phrase_candidates(chunk: str) -> list[str]:
    """Contiguous word runs from a chunk, longest first (pure).

    Drawn from within one sentence so the phrase reads as something a person
    might type, and kept verbatim -- short words included.

    Filtering short words out is the obvious implementation and it is wrong:
    it turns "enable planning to emerge while training" into "enable planning
    emerge while training", a string no user would type, so the set would
    measure retrieval of mangled pseudo-phrases. Function words are instead
    barred only at the window's edges, where they make a fragment.
    """
    out: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", chunk):
        words = re.findall(r"[A-Za-z][A-Za-z-]*", sentence)
        if len(words) < PHRASE_MAX_WORDS:
            continue
        for size in range(PHRASE_MAX_WORDS, PHRASE_MIN_WORDS - 1, -1):
            for start in range(0, len(words) - size + 1):
                window = words[start : start + size]
                if window[0].lower() in FUNCTION_WORDS or window[-1].lower() in FUNCTION_WORDS:
                    continue
                out.append(" ".join(window))
    return out


def has_function_word_edge(words: list[str]) -> bool:
    """Whether a word list begins or ends on a function word (pure).

    The rule `phrase_candidates` applies when drawing a window, factored out so
    the perturbations apply the same one to their output. A perturbation that
    leaves "the" at the edge has turned a phrase into a fragment, which is the
    defect the original rule exists to prevent.
    """
    return bool(words) and (
        words[0].lower() in FUNCTION_WORDS or words[-1].lower() in FUNCTION_WORDS
    )


def swap_adjacent_words(phrase: str, rng: random.Random) -> str | None:
    """Swap one adjacent pair of words (pure given `rng`); None if impossible.

    Models a user who remembers the words but not the order. Predicted to be a
    no-op for the lexical arm: `plainto_tsquery` builds an order-free AND of
    stemmed lexemes, so the set of matching documents is unchanged and only
    `ts_rank`'s ordering within it can move. That prediction is the reason to
    measure it -- if the lexical arm's phrase advantage survives reordering,
    the advantage is bag-of-words matching rather than phrase matching.
    """
    words = phrase.split()
    positions = list(range(len(words) - 1))
    rng.shuffle(positions)
    for i in positions:
        swapped = list(words)
        swapped[i], swapped[i + 1] = swapped[i + 1], swapped[i]
        if swapped != words and not has_function_word_edge(swapped):
            return " ".join(swapped)
    return None


def drop_interior_word(phrase: str, rng: random.Random) -> str | None:
    """Delete one non-edge word (pure given `rng`); None if impossible.

    Models a user who half-remembers the phrase. Only interior words are
    eligible, so the result keeps the edges that made the original read as
    something a person types. Predicted to *grow* the lexical match set: one
    fewer term in the AND matches more documents, so the gold document stops
    being the only exact match and ranking has to do the work.
    """
    words = phrase.split()
    if len(words) < 3:
        return None
    positions = list(range(1, len(words) - 1))
    rng.shuffle(positions)
    for i in positions:
        kept = words[:i] + words[i + 1 :]
        if not has_function_word_edge(kept):
            return " ".join(kept)
    return None


def transpose_characters(phrase: str, rng: random.Random) -> str | None:
    """Transpose two adjacent characters in the longest word (pure given `rng`).

    Models a typo or a misremembered spelling. The longest word is chosen
    because it carries the most information: damaging "the" changes nothing a
    stemmer would not absorb. Predicted to be the harshest of the three --
    Postgres has no fuzzy matching here, so the damaged lexeme fails its half
    of the AND and the gold document can leave the candidate pool entirely,
    which would show up as recall@10 falling rather than recall@1.
    """
    words = phrase.split()
    candidates = sorted(
        (i for i, w in enumerate(words) if len(w) >= TYPO_MIN_WORD and w.isalpha()),
        key=lambda i: len(words[i]),
        reverse=True,
    )
    for i in candidates:
        word = words[i]
        offsets = [j for j in range(len(word) - 1) if word[j] != word[j + 1]]
        if not offsets:
            continue
        j = rng.choice(offsets)
        typo = word[:j] + word[j + 1] + word[j] + word[j + 2 :]
        damaged = list(words)
        damaged[i] = typo
        if not has_function_word_edge(damaged):
            return " ".join(damaged)
    return None


#: Perturbation per derived kind. A mapping rather than a chain of ifs so that
#: `perturb` reports coverage per kind without knowing what any of them do.
PERTURBATIONS = {
    "phrase-reordered": swap_adjacent_words,
    "phrase-dropped": drop_interior_word,
    "phrase-typo": transpose_characters,
}


def perturbed_queries(queries: list[Query]) -> list[Query]:
    """Derive the perturbed sets from the `phrase` set (pure).

    Paired by construction: every derived query keeps the gold label of the
    verbatim phrase it came from, so a drop in recall is attributable to the
    perturbation and not to having drawn a different sample of documents. That
    pairing is the whole design -- an independently drawn "imperfect phrase"
    set would confound the perturbation with the draw.

    Seeded per source phrase rather than per run, so the output does not depend
    on the order the sets are visited in.
    """
    out: list[Query] = []
    for kind, perturb in PERTURBATIONS.items():
        for query in queries:
            if query.kind != "phrase":
                continue
            rng = random.Random(f"{PERTURB_SEED}:{kind}:{query.query}")
            perturbed = perturb(query.query, rng)
            if perturbed is not None and perturbed != query.query:
                out.append(Query(query=perturbed, gold=query.gold, kind=kind))
    return out


# --------------------------------------------------------------------------
# A3 pure functions: the lexically unreachable kinds and the title variants
# --------------------------------------------------------------------------

#: Camel-case, acronym and separator boundaries inside one identifier. The
#: acronym rule splits `XMLParser` into `XML` + `Parser`, not `XMLP` + `arser`.
IDENTIFIER_BOUNDARY_RE = re.compile(r"[-_]|(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
IDENTIFIER_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[_-][A-Za-z0-9]+)*")
CAMEL_BOUNDARY_RE = re.compile(r"[a-z0-9][A-Z]|[A-Z][A-Z][a-z]")


def split_identifier(token: str) -> str | None:
    """What a person types for an identifier: `InstantNGP` -> `instant ngp` (pure).

    None when the token has one part, which is the case where the typed form
    and the identifier are the same word and there is nothing to measure.
    """
    parts = [p for p in IDENTIFIER_BOUNDARY_RE.split(token) if p]
    if len(parts) < 2:
        return None
    return " ".join(p.lower() for p in parts)


#: Identifier parts beyond this are encoded data (base64, hashes), not a name.
IDENTIFIER_MAX_PARTS = 4
#: An acronym whose plural `s` the acronym rule splits off: `CACTUs` -> `cact us`.
ACRONYM_PLURAL_RE = re.compile(r"[A-Z]{2}[a-z](?![a-z])")


def is_typed_identifier(token: str) -> bool:
    """Whether a person would type `token` split as an identifier (pure).

    Rejected, each seen in the 2026-11-30 build: grant numbers, DOIs and dates
    (a run of four or more digits), encoded data (more than
    `IDENTIFIER_MAX_PARTS` parts), a one-letter fragment a case split cuts off
    (`CLaboratory` -> `c laboratory`), and an acronym's plural split off
    (`CACTUs`), and a mixed-case acronym cut into syllables (`LoRA` -> `lo
    ra`, `ConvNeXt` -> `conv ne xt`). A one-character part between separators
    stays: `GPT-4`, `ROUGE-L`.
    """
    parts = [p for p in IDENTIFIER_BOUNDARY_RE.split(token) if p]
    # Case splits only, segment by segment: a part between separators is
    # whatever the author typed (`R-CNN`, `GPT-4`), so no rule below applies to it.
    case_splits = [
        pieces
        for segment in re.split(r"[-_]", token)
        if len(pieces := [p for p in IDENTIFIER_BOUNDARY_RE.split(segment) if p]) > 1
    ]
    return not (
        len(parts) > IDENTIFIER_MAX_PARTS
        or any(len(p) == 1 and p.isalpha() for pieces in case_splits for p in pieces)
        or re.search(r"\d{4}", token)
        or ACRONYM_PLURAL_RE.search(token)
        or any(
            len(a) <= 2 and a.istitle() and (b.isupper() or len(b) <= 2)
            for pieces in case_splits
            for a, b in zip(pieces, pieces[1:], strict=False)
        )
    )


def identifier_candidates(chunk: str) -> list[str]:
    """Identifier-shaped tokens in a chunk, longest first then alphabetical (pure).

    Camel-case and underscore-joined tokens qualify; a hyphenated token only
    when it carries a capital or a digit (`T5-base`), because `well-known` is
    a word. Tokens `is_typed_identifier` rejects are left out. The order is
    explicit: iterating a set varies with the process's hash seed, and the
    build must be reproducible.
    """
    found: set[str] = set()
    for token in IDENTIFIER_TOKEN_RE.findall(chunk):
        if split_identifier(token) is None or not is_typed_identifier(token):
            continue
        camel = bool(CAMEL_BOUNDARY_RE.search(token))
        hyphen_id = "-" in token and any(c.isupper() or c.isdigit() for c in token)
        if camel or "_" in token or hyphen_id:
            found.add(token)
    return sorted(found, key=lambda t: (-len(t), t))


def corrupt_word(word: str, rng: random.Random) -> str | None:
    """One typo in an alphabetic word, first letter kept (pure given `rng`).

    The three slips people make: swap two neighbours, drop a letter, double a
    letter. All three leave the stemmed lexeme different from the original, so
    the full-text arm cannot match it. None if the word is too short or not
    alphabetic.
    """
    if len(word) < TYPO_MIN_WORD or not word.isalpha():
        return None
    options: set[str] = set()
    for j in range(1, len(word) - 1):
        if word[j] != word[j + 1]:
            options.add(word[:j] + word[j + 1] + word[j] + word[j + 2 :])
        options.add(word[:j] + word[j + 1 :])
        options.add(word[:j] + word[j] + word[j:])
    options.discard(word)
    if not options:
        return None
    return rng.choice(sorted(options))


def corrupt_phrase(phrase: str, rng: random.Random) -> str | None:
    """Corrupt one word of a short phrase, chosen by `rng` (pure given `rng`)."""
    words = phrase.split()
    eligible = [i for i, w in enumerate(words) if len(w) >= TYPO_MIN_WORD and w.isalpha()]
    rng.shuffle(eligible)
    for i in eligible:
        damaged = corrupt_word(words[i], rng)
        if damaged is not None:
            return " ".join(words[:i] + [damaged] + words[i + 1 :])
    return None


#: A word with hyphens only inside it: `well-known`, never `max-`. Used for the A3
#: draws; `phrase_candidates` keeps its looser pattern so the legacy `phrase`
#: set draws as it did.
HYPHENATED_WORD_RE = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)*")


def two_word_candidates(chunk: str) -> list[str]:
    """Adjacent word pairs inside one sentence, longest first (pure).

    Same edge rule as `phrase_candidates`: a pair that begins or ends on a
    function word is a fragment. Longer pairs first because long words are the
    rare ones, and a pair has to be a known item to be used.
    """
    seen: set[str] = set()
    for sentence in re.split(r"(?<=[.!?])\s+", chunk):
        words = HYPHENATED_WORD_RE.findall(sentence)
        for a, b in zip(words, words[1:], strict=False):
            if not has_function_word_edge([a, b]):
                seen.add(f"{a} {b}")
    return sorted(seen, key=lambda p: (-len(p), p))


#: Characters whose presence in stored text defeats the text configuration:
#: the soft hyphen, and the Latin ligature block (ff, fi, fl, ffi, ffl, ft, st).
SOFT_HYPHEN = "­"
LIGATURES = "".join(chr(c) for c in range(0xFB00, 0xFB07))
#: SQL-side prefilter for `mangled_phrase_candidates`: a soft hyphen, a
#: ligature, or a letter-hyphen-space-letter line-break shape. Only narrows the
#: chunks read; the Python detector decides.
MANGLE_SQL_RE = f"[{SOFT_HYPHEN}{LIGATURES}]|[[:alpha:]]-[[:space:]]+[[:alpha:]]"


def _as_line_breaks(raw: str) -> str:
    """Soft hyphens deleted, ligatures expanded (NFKC) (pure).

    A soft hyphen marks a break point inside one word, never a compound's
    hyphen, so deleting it is always right; only hard line-break hyphens are
    ambiguous.
    """
    return unicodedata.normalize("NFKC", re.sub(f"{SOFT_HYPHEN}[ \\t]*\\n?[ \\t]*", "", raw))


def break_joins(raw: str) -> list[tuple[str, str]]:
    """(left, right) for each line-break hyphen `normalize_mangled` would join (pure).

    Soft hyphens are not breaks here: they are deleted. Breaks `dehyphenate`
    keeps hyphenated (a function-word continuation, a compound prefix) are
    left out. Whether a join is right is a corpus question, not decided here:
    `physics-\\nconstrained` joins to a word nobody types.
    """
    return [
        (m.group("left"), m.group("right"))
        for m in HYPHEN_BREAK_RE.finditer(_as_line_breaks(raw))
        if "-" not in dehyphenate(m.group(0))
    ]


def normalize_mangled(raw: str, compounds: frozenset[tuple[str, str]] = frozenset()) -> str:
    """The text a person would type for a span the extractor mangled (pure).

    Soft hyphens deleted, ligatures expanded (NFKC); a line-break hyphen listed
    in `compounds` keeps its hyphen (`physics-constrained`); the others are joined
    by `dehyphenate` (which leaves function-word continuations and compound
    prefixes alone); whitespace collapsed.
    """

    def keep(match: re.Match[str]) -> str:
        left, right = match.group("left"), match.group("right")
        return f"{left}-{right}" if (left, right) in compounds else match.group(0)

    cleaned = HYPHEN_BREAK_RE.sub(keep, _as_line_breaks(raw))
    return " ".join(dehyphenate(cleaned).split())


def mangled_phrase_candidates(chunk: str) -> list[tuple[str, str]]:
    """(raw span, clean phrase) pairs where the stored text is mangled (pure).

    The raw span is a literal substring of the chunk, newlines and all. The
    clean phrase is what a person types for it. A window qualifies when the
    clean form differs from the raw one beyond whitespace, is 3-6 plain words,
    and does not begin or end on a function word. Whether the text
    configuration then fails to match it is a database question, not decided
    here. Trailing sentence punctuation on the last word is left out of the span.
    """
    tokens = list(re.finditer(r"\S+", chunk))
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for size in range(PHRASE_MAX_WORDS + 2, PHRASE_MIN_WORDS - 1, -1):
        for start in range(len(tokens) - size + 1):
            last = tokens[start + size - 1]
            trimmed = last.group().rstrip(".,;:!?)")
            end = last.start() + len(trimmed)
            raw = chunk[tokens[start].start() : end]
            clean = normalize_mangled(raw)
            if clean == " ".join(raw.split()) or clean in seen:
                continue
            words = clean.split()
            if not PHRASE_MIN_WORDS <= len(words) <= PHRASE_MAX_WORDS:
                continue
            if not all(HYPHENATED_WORD_RE.fullmatch(w) for w in words):
                continue
            if has_function_word_edge(words):
                continue
            seen.add(clean)
            out.append((raw, clean))
    return out


def drop_title_word(title: str, rng: random.Random) -> str | None:
    """Delete one interior word of a title, content words preferred (pure given `rng`).

    The edge words stay: a title is often remembered by how it starts and ends.
    Unlike `drop_interior_word` there is no function-word edge rule, because
    titles legitimately begin with "A" or "The".
    """
    words = title.split()
    if len(words) < 4:
        return None
    interior = list(range(1, len(words) - 1))
    content = [i for i in interior if words[i].lower() not in FUNCTION_WORDS]
    pool = content or interior
    i = rng.choice(pool)
    return " ".join(words[:i] + words[i + 1 :])


def swap_title_words(title: str, rng: random.Random) -> str | None:
    """Swap one adjacent pair of different words in a title (pure given `rng`)."""
    words = title.split()
    if len(words) < 3:
        return None
    positions = [i for i in range(len(words) - 1) if words[i] != words[i + 1]]
    if not positions:
        return None
    i = rng.choice(positions)
    swapped = list(words)
    swapped[i], swapped[i + 1] = swapped[i + 1], swapped[i]
    return " ".join(swapped)


TITLE_VARIANTS = {"title-dropped": drop_title_word, "title-reordered": swap_title_words}


def title_variant_queries(queries: list[Query], seed: int) -> list[Query]:
    """Rule-based variants of the `title` queries, same gold (pure).

    Seeded per source title, so the output does not depend on visit order.
    """
    out: list[Query] = []
    for kind, variant in TITLE_VARIANTS.items():
        for query in queries:
            if query.kind != "title":
                continue
            rng = random.Random(f"{seed}:{kind}:{query.query}")
            changed = variant(query.query, rng)
            if changed is not None and changed != query.query:
                out.append(Query(query=changed, gold=query.gold, kind=kind))
    return out


PARAPHRASE_INSTRUCTIONS = (
    "For each item, write ONE paraphrase of the title: the words a person would "
    "type into a search box to find this paper from memory. Do not copy the title's "
    "words where a synonym exists. Use no other source. Reply as JSON, copying "
    '"build_token" unchanged from this file: '
    '{"build_token": "...", "items": [{"id": "...", "paraphrase": "..."}]}.'
)


def paraphrase_files(
    titles: list[Query],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """(titles-only input for the blind agent, key file) (pure).

    The input carries an id and a title and nothing else: no gold, no path, no
    paper text, plus a `build_token`. The key stays out of the agent's reach:
    `{"build_token", "gold": {id: gold}}`. The token is the SHA-256 of the
    instructions and items, so it changes whenever any title or id does, and an
    answers file written for another build cannot be applied to this one.
    """
    items = []
    key: dict[str, str] = {}
    for i, query in enumerate(titles, start=1):
        ident = f"para-{i:04d}"
        items.append({"id": ident, "title": query.query})
        key[ident] = query.gold
    body = {"instructions": PARAPHRASE_INSTRUCTIONS, "items": items}
    token = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return {"build_token": token, **body}, {"build_token": token, "gold": key}


def paraphrase_queries(
    key_payload: dict[str, Any], titles_payload: dict[str, Any], answers: Any
) -> tuple[list[Query], list[str]]:
    """Read a paraphrase file back into queries keyed to their gold (pure).

    `answers` is `{"build_token": "...", "items": [{"id", "paraphrase"}]}`.
    Raises ValueError unless the answers, the titles file and the key file all
    carry the same `build_token`: ids are bare positions, so without the token
    answers for another build would key every paraphrase to the wrong gold.
    Rejected, with a reason: an unknown id, a blank paraphrase, a repeated id,
    and one that is the title again once case and spacing are ignored (that is
    a copy, not a paraphrase). Ids with no answer are not problems; the caller
    reports the count.
    """
    token = key_payload.get("build_token")
    answered = answers.get("build_token") if isinstance(answers, dict) else None
    if not token or titles_payload.get("build_token") != token:
        raise ValueError("the titles file and the key file are from different builds")
    if answered != token:
        raise ValueError(
            "the answers file carries build_token "
            f"{answered!r}, not this build's {token!r}: "
            "answers written for another build would be keyed to the wrong papers"
        )
    key = key_payload["gold"]
    entries = list(answers.get("items") or [])
    titles = {i["id"]: i["title"] for i in titles_payload["items"]}

    def norm(value: str) -> str:
        return " ".join(value.lower().split())

    accepted: dict[str, str] = {}
    problems: list[str] = []
    for entry in entries:
        ident = str(entry.get("id"))
        text_value = str(entry.get("paraphrase") or "").strip()
        if ident not in key:
            problems.append(f"{ident}: unknown id")
        elif ident in accepted:
            problems.append(f"{ident}: repeated id")
        elif not text_value:
            problems.append(f"{ident}: blank paraphrase")
        elif norm(text_value) == norm(titles.get(ident, "")):
            problems.append(f"{ident}: paraphrase is the title")
        else:
            accepted[ident] = text_value
    queries = [
        Query(query=accepted[i], gold=key[i], kind="paraphrase") for i in sorted(accepted)
    ]
    return queries, problems


def parse_kinds(spec: str) -> tuple[str, ...]:
    """Kinds a `build` run draws, from a comma list; `hard` expands (pure)."""
    kinds: list[str] = []
    for name in (s.strip() for s in spec.split(",") if s.strip()):
        group = ("title", *HARD_KINDS) if name == "hard" else (name,)
        for kind in group:
            if kind not in BUILD_KINDS:
                raise ValueError(f"unknown kind {kind!r}; expected one of {BUILD_KINDS} or 'hard'")
            if kind not in kinds:
                kinds.append(kind)
    return tuple(kinds)


#: The size and collection `eval/queries.json` was drawn with (its own header
#: and its 60 queries per kind).
CONTROL_N = 60
CONTROL_COLLECTION = "papers"


def is_control_build(
    kinds: tuple[str, ...],
    seed: int,
    *,
    n: int = CONTROL_N,
    collection: str = CONTROL_COLLECTION,
) -> bool:
    """Whether a build is the one that made `eval/queries.json` (pure).

    Exactly the legacy kinds, at the default seed, size and collection. Any
    other draw would write a different set under the control's name.
    """
    return (
        set(kinds) == set(LEGACY_KINDS)
        and seed == SEED
        and n == CONTROL_N
        and collection == CONTROL_COLLECTION
    )


def default_output(
    kinds: tuple[str, ...],
    seed: int = SEED,
    *,
    n: int = CONTROL_N,
    collection: str = CONTROL_COLLECTION,
) -> Path:
    """Where a build writes by default (pure).

    The control build keeps the checked-in control path. Anything else goes
    outside the repo (decision 2026-11-26, "Outside the repo").
    """
    if is_control_build(kinds, seed, n=n, collection=collection):
        return Path("eval/queries.json")
    return Path(HARD_OUT_DIR).expanduser() / "hard-queries.json"


def check_output_path(
    path: Path,
    kinds: tuple[str, ...],
    seed: int,
    *,
    n: int = CONTROL_N,
    collection: str = CONTROL_COLLECTION,
) -> None:
    """Refuse any output inside the repository but the control file's own build (pure).

    The repository is public and the A3 sets hold library titles, so nothing
    but `eval/queries.json` may be written under it, and that only by the build
    that made it (`is_control_build`). Raises ValueError with the reason.
    """
    control = Path(__file__).resolve().parents[1] / "eval" / "queries.json"
    if path.expanduser().resolve() == control:
        if is_control_build(kinds, seed, n=n, collection=collection):
            return
        raise ValueError(
            "eval/queries.json is the control for every historical number and is only "
            f"rebuilt by exactly the kinds {', '.join(LEGACY_KINDS)} at the default seed, "
            f"-n {CONTROL_N} and collection {CONTROL_COLLECTION!r}; "
            "write other builds elsewhere (default: ~/.local/share/cementic/eval/)"
        )
    if inside_repo(path):
        raise ValueError(
            f"{path} is inside the repository, which is public and must not hold query "
            "sets or paraphrase titles; write outside it (default: ~/.local/share/cementic/eval/)"
        )


def write_query_set(
    path: Path,
    collection: str,
    seed: int,
    queries: list[Query],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a query file and return its SHA-256, seed and per-kind counts."""
    payload: dict[str, Any] = {
        "collection": collection,
        "seed": seed,
        "depth": DEFAULT_DEPTH,
        "queries": [asdict(q) for q in queries],
        **(extra or {}),
    }
    return dump_query_payload(path, payload)


def dump_query_payload(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Write `payload` as the harness's canonical JSON; report what was written."""
    body = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    counts: dict[str, int] = {}
    for q in payload["queries"]:
        counts[q["kind"]] = counts.get(q["kind"], 0) + 1
    return {
        "sha256": hashlib.sha256(body.encode()).hexdigest(),
        "seed": payload.get("seed"),
        "counts": dict(sorted(counts.items())),
    }


def format_table(
    name: str, rows: dict[str, tuple[float, float, float]], n: int, depth: int
) -> str:
    """Render one set's scores (pure).

    The depth is in the heading because scores taken at different depths are
    not comparable, and a table that omits it invites exactly that comparison.
    """
    lines = [
        f"\n{name}  (n={n}, depth={depth})",
        f"  {'arm':<10} {'recall@1':>9} {'recall@10':>10} {'MRR':>7}",
    ]
    for arm, (r1, r10, mrr) in rows.items():
        lines.append(f"  {arm:<10} {r1:>9.3f} {r10:>10.3f} {mrr:>7.3f}")
    return "\n".join(lines)


def fused_ranking(
    vector: list[str], lexical: list[str], lead: str | None, depth: int
) -> list[str]:
    """The document ranking `search` returns for these arms and this lead (pure).

    ``lead=None`` is plain reciprocal rank fusion with nobody routed. Mirrors
    `Searcher._merge_arms` rather than calling it: with one arm empty that
    method collapses the other arm to documents and then cuts to `depth`, as the
    fused path does. `ablate` checks this
    mirror against the live system by requiring the ``shipped`` row to
    reproduce `score` exactly.
    """
    if not vector or not lexical:
        return deduplicate(vector or lexical)[:depth]
    if lead is None:
        ordering = reciprocal_rank_fusion(deduplicate(vector), deduplicate(lexical))
    else:
        ordering = combine(vector, lexical, lead=lead)
    return ordering[:depth]


def lead_tiebreak_ranking(
    vector: list[str], lexical: list[str], lead: str, depth: int
) -> list[str]:
    """`fused_ranking`, but exact score ties go to the leading arm's rank (pure).

    Reimplements `combine` rather than calling it, because the tie order is the
    one thing `combine` does not expose: its `sorted` runs over a vector-first
    dict, so a tie falls to the vector arm. Here the sort key is (-score, rank in
    the leading arm), with documents the leading arm lacks after it; among those
    the order is stable, as in `combine`. Rank 1 stays the leading arm's first
    document. Mirrors `~/.cache/cementic-audit-2026-11-17/probe_a5_ties.py`.
    """
    if not vector or not lexical:
        return deduplicate(vector or lexical)[:depth]
    vector_documents, lexical_documents = deduplicate(vector), deduplicate(lexical)
    leading = vector_documents if lead == "vector" else lexical_documents
    lead_rank = {document: i for i, document in enumerate(leading)}
    scores: dict[str, float] = {}
    for ranking in (vector_documents, lexical_documents):
        for rank, document in enumerate(ranking, start=1):
            scores[document] = scores.get(document, 0.0) + 1.0 / (RRF_K + rank)
    fused = sorted(scores, key=lambda d: (-scores[d], lead_rank.get(d, len(lead_rank))))
    return deduplicate(leading[:1] + fused)[:depth]


def gold_rank(ranking: list[str], gold: str) -> float:
    """1-based position of `gold`, or `UNRANKED` when absent (pure).

    The same marker `summarise` uses, not ``inf``. Two absence markers are two
    chances to compare one against the other: with ``inf`` here, a caller that
    mixed this with `score_arm`'s ranks would find ``UNRANKED < inf`` and score a
    miss as a win (2026-11-18 review). "Worst" must have one spelling.
    """
    try:
        return float(ranking.index(gold) + 1)
    except ValueError:
        return float(UNRANKED)


def policy_ranking(record: ArmRecord, policy: str, depth: int) -> list[str]:
    """The ranking one rank-1 policy produces for one query (pure).

    ``oracle`` reads the gold label, which is what makes it a ceiling and not a
    system. On a tie it keeps vector-lead, the shipped default. The single-arm
    policies bypass fusion entirely: they are the baseline the fused rows are
    compared against.
    """
    if policy == "oracle":
        options = [
            fused_ranking(record.vector, record.lexical, lead, depth)
            for lead in ("vector", "lexical")
        ]
        return min(options, key=lambda ranking: gold_rank(ranking, record.gold))
    single_arm = {"vector_only": record.vector, "lexical_only": record.lexical}
    if policy in single_arm:
        return deduplicate(single_arm[policy])[:depth]
    if policy in TIEBREAK_BASE:
        lead = {
            "shipped_lead_tiebreak": record.shipped_lead,
            "lexical_lead_tiebreak": "lexical",
            "vector_lead_tiebreak": "vector",
        }[policy]
        return lead_tiebreak_ranking(record.vector, record.lexical, lead, depth)
    leads: dict[str, str | None] = {
        "shipped": record.shipped_lead,
        "none": None,
        "vector": "vector",
        "lexical": "lexical",
    }
    if policy not in leads:
        raise ValueError(f"unknown policy {policy!r}; expected one of {POLICIES}")
    return fused_ranking(record.vector, record.lexical, leads[policy], depth)


def ablation(
    records: list[ArmRecord], depth: int
) -> dict[str, dict[str, tuple[float, float, float, int, int]]]:
    """Per set, per policy: (recall@1, recall@10, MRR, better, worse) (pure).

    ``better`` and ``worse`` count queries whose gold rank beats or trails the
    shipped policy's on the same query -- the paired comparison, which a
    difference of means over n=60 hides. Both are zero for ``shipped`` itself.
    """
    by_kind: dict[str, list[ArmRecord]] = {}
    for record in records:
        by_kind.setdefault(record.kind, []).append(record)

    out: dict[str, dict[str, tuple[float, float, float, int, int]]] = {}
    for kind, group in by_kind.items():
        shipped = [gold_rank(policy_ranking(r, "shipped", depth), r.gold) for r in group]
        rows: dict[str, tuple[float, float, float, int, int]] = {}
        for policy in POLICIES:
            totals = [0, 0, 0.0]
            better = worse = 0
            for record, base in zip(group, shipped):
                ranking = policy_ranking(record, policy, depth)
                r1, r10, rr = metrics(ranking, record.gold)
                totals[0] += r1
                totals[1] += r10
                totals[2] += rr
                rank = gold_rank(ranking, record.gold)
                better += rank < base
                worse += rank > base
            n = len(group)
            rows[policy] = (totals[0] / n, totals[1] / n, totals[2] / n, better, worse)
        out[kind] = rows
    return out


def format_ablation(
    kind: str, rows: dict[str, tuple[float, float, float, int, int]], n: int, depth: int
) -> str:
    """Render one set's ablation (pure). `better`/`worse` are against `shipped`."""
    width = max([14, *map(len, rows)])
    lines = [
        f"\n{kind}  (n={n}, depth={depth})",
        f"  {'policy':<{width}} {'recall@1':>9} {'recall@10':>10} {'MRR':>7} "
        f"{'better':>7} {'worse':>6}",
    ]
    for policy, (r1, r10, mrr, better, worse) in rows.items():
        lines.append(
            f"  {policy:<{width}} {r1:>9.3f} {r10:>10.3f} {mrr:>7.3f} {better:>7} {worse:>6}"
        )
    return "\n".join(lines)


Paired = tuple[int, int, float]


def tiebreak_comparison(
    records: list[ArmRecord], depth: int
) -> dict[str, dict[str, tuple[str, Paired, Paired]]]:
    """Per set, per A5 policy: (base, recall@1 paired, any-rank paired) (pure).

    Each policy is paired against the policy it differs from only in tie order
    (`TIEBREAK_BASE`), with `paired_at_1` and `paired`: (better, worse, sign-test
    p). The ``shipped_lead_tiebreak`` entry is the pre-registered A5 reading
    against ``shipped``. Recall@1 is structurally (0, 0, 1.0): both orders pin
    the leading arm's first document, so the tie-break acts only below rank 1.
    """
    by_kind: dict[str, list[ArmRecord]] = {}
    for record in records:
        by_kind.setdefault(record.kind, []).append(record)
    out: dict[str, dict[str, tuple[str, Paired, Paired]]] = {}
    for kind, group in by_kind.items():
        rows: dict[str, tuple[str, Paired, Paired]] = {}
        for policy, base in TIEBREAK_BASE.items():
            new = [int(gold_rank(policy_ranking(r, policy, depth), r.gold)) for r in group]
            old = [int(gold_rank(policy_ranking(r, base, depth), r.gold)) for r in group]
            rows[policy] = (base, paired_at_1(new, old), paired(new, old))
        out[kind] = rows
    return out


def format_tiebreak_comparison(
    kind: str, rows: dict[str, tuple[str, Paired, Paired]]
) -> str:
    """Render one set's A5 paired comparison (pure)."""
    lines = [
        f"\n{kind}: A5 tie-break vs its untied counterpart "
        "(better/worse = tie-break wins/loses)",
        f"  {'policy':<22} {'vs':<8} {'recall@1 b/w':>13} {'p':>8} "
        f"{'any-rank b/w':>13} {'p':>8}",
    ]
    for policy, (base, (b1, w1, p1), (b, w, p)) in rows.items():
        lines.append(
            f"  {policy:<22} {base:<8} {f'{b1}/{w1}':>13} {f'p={p1:.2g}':>8} "
            f"{f'{b}/{w}':>13} {f'p={p:.2g}':>8}"
        )
    return "\n".join(lines)


def span_token_range(chunk_size: int, overlap: int, skip: int, count: int) -> tuple[int, int]:
    """Token interval covered by chunks ``skip .. skip+count-1`` (pure).

    `chunk_text` slides a `chunk_size` window by ``chunk_size - overlap``, so
    chunk ``i`` starts at ``i * step``.
    """
    step = chunk_size - overlap
    return skip * step, (skip + count - 1) * step + chunk_size


def format_for(spec: ModelSpec, text: str, *, query: bool) -> str:
    """The exact string a model embeds for a query or a document (pure)."""
    if spec.nomic:
        formatter = format_query_text_for_model if query else format_document_text_for_model
        return formatter(text, spec.gguf)
    return (spec.query_prefix if query else spec.document_prefix) + text


#: Rank of a query an arm cannot have answered: the gold document is in no
#: pool row, or the query itself was refused. A large integer rather than
#: ``len(pool) + 1`` because that is a real position and was read as one -- a
#: one-document pool turned every absent gold into a top-10 hit, so a query no
#: arm answered scored positive recall (2026-11-13 audit).
UNRANKED = 10**6


def gold_rank_and_margin(
    similarities: list[float], pool_documents: list[int], gold: int
) -> tuple[int, float]:
    """Rank of the gold document by its best chunk, and its margin (pure).

    A document is represented by its best chunk, as search collapses chunks to
    documents. Rank 1 is best. A gold document with no chunk in the pool is
    ``UNRANKED``, not "one past the last document": see that constant.
    """
    best: dict[int, float] = {}
    for similarity, document in zip(similarities, pool_documents, strict=True):
        if similarity > best.get(document, -math.inf):
            best[document] = similarity
    if gold not in best:
        return UNRANKED, -math.inf
    mine = best.pop(gold)
    rank = 1 + sum(1 for other in best.values() if other > mine)
    margin = mine - max(best.values()) if best else 0.0
    return rank, margin


def sign_test(better: int, worse: int) -> float:
    """Two-sided exact binomial p-value for a paired win/loss count (pure).

    Ties are dropped, as in the v1.5 comparison this replaces.
    """
    n = better + worse
    if n == 0:
        return 1.0
    tail: float = sum(math.comb(n, k) for k in range(0, min(better, worse) + 1)) / 2**n
    return min(1.0, 2 * tail)


def summarise(ranks: list[int], margins: list[float]) -> dict[str, float]:
    """recall@1, recall@10, MRR and mean finite margin over one arm (pure).

    An ``UNRANKED`` query counts toward the denominator and earns nothing: a
    miss is a miss, and the size of the pool must not turn it into a hit.
    """
    n = len(ranks)
    if n == 0:
        return {"recall@1": 0.0, "recall@10": 0.0, "MRR": 0.0, "margin": float("nan")}
    ranked = [rank for rank in ranks if rank < UNRANKED]
    finite = [m for m in margins if math.isfinite(m)]
    return {
        "recall@1": sum(r == 1 for r in ranked) / n,
        "recall@10": sum(r <= 10 for r in ranked) / n,
        "MRR": sum(1 / r for r in ranked) / n,
        "margin": sum(finite) / len(finite) if finite else float("nan"),
    }


def paired(ranks: list[int], baseline: list[int]) -> tuple[int, int, float]:
    """(better, worse, sign-test p) of one arm against the baseline (pure)."""
    better = sum(a < b for a, b in zip(ranks, baseline, strict=True))
    worse = sum(a > b for a, b in zip(ranks, baseline, strict=True))
    return better, worse, sign_test(better, worse)


def paired_at_1(ranks: list[int], baseline: list[int]) -> tuple[int, int, float]:
    """(better, worse, sign-test p) on recall@1 alone (pure).

    A query counts only when exactly one arm ranks its gold first. `paired`
    counts any rank movement, so 8 -> 3 there is a win; the rider rule is
    pre-registered on recall@1, where that query is a tie.
    """
    better = sum(a == 1 and b != 1 for a, b in zip(ranks, baseline, strict=True))
    worse = sum(a != 1 and b == 1 for a, b in zip(ranks, baseline, strict=True))
    return better, worse, sign_test(better, worse)


def shared_pool(pools: list[list[Any]]) -> list[int]:
    """Indices every pool holds a vector for (pure).

    The pools are the arms of one granularity, row-aligned, with None where the
    model refused a chunk. Scoring each arm on its own surviving rows lets a
    refusal delete a distractor from one arm and not from the control; every
    arm has to be scored on the rows they all have.

    No pools at all shares no rows. A baseline-only comparison passes one arm,
    and an empty list here used to raise IndexError out of `compare-models`
    (2026-11-13 audit).
    """
    if not pools:
        return []
    return [i for i in range(len(pools[0])) if all(pool[i] is not None for pool in pools)]


#: Rider thresholds and tables. Policy, kept out of the functions.
#:
#: A chunk is punctuation-dominated when at least this share of its
#: whitespace-separated words contain no letter or digit (the dots of a
#: dot-leader table of contents). Measured on the 4,000 sample chunks: the
#: share is below 0.45 for 98% of them and above 0.73 for every chunk the
#: server refused, with 75 chunks at or above this value.
PUNCTUATION_WORD_SHARE = 0.5

#: Significance level of the rider rule, pre-registered 2026-10-23.
RIDER_P = 0.01

#: Name and cache file of the rider arm, next to the other models' caches.
RIDERS_ARM = "v2-moe+riders"

#: Where a structure-aware chunker may cut: a Markdown heading line, and a line
#: holding only form feeds (the page break PyMuPDF text output would write).
#: Form feeds inside a line are glyph noise from math fonts in this corpus and
#: are deliberately not a boundary.
HEADING_RE = re.compile(r"(?m)^#{1,6} \S")
PAGE_BREAK_RE = re.compile(r"(?m)^\f+[ \t]*\n")

#: A line-break hyphen: letters, the hyphen, then a break (newline or spaces)
#: and a continuation. `max- imizing` and `func-\ntion` are both this shape.
HYPHEN_BREAK_RE = re.compile(
    r"(?P<left>[^\W\d_]+)-(?:[ \t]*\n[ \t]*|[ \t]+)(?P<right>[^\W\d_]+)"
)
WORD_RE = re.compile(r"[^\W\d_]+")

#: Left fragments that start a real compound, so `well-\nknown` keeps its
#: hyphen. The continuation being a function word (`fixed-\nand`) keeps it too.
COMPOUND_PREFIXES = frozenset(
    "well self non cross high low long short large small real state end first "
    "second multi inter intra semi anti pre post sub".split()
)
#: ... except these, which join: `multi-\nvariate` is one word.
JOINING_PREFIXES = frozenset("multi inter intra semi anti pre post sub non".split())


def is_punctuation_dominated(chunk: str) -> bool:
    """Whether most of a chunk's words are bare punctuation (pure). 2b."""
    words = chunk.split()
    if not words:
        return True
    bare = sum(not any(ch.isalnum() for ch in word) for word in words)
    return bare / len(words) >= PUNCTUATION_WORD_SHARE


def dehyphenate(text: str) -> str:
    """Join words a PDF line break split with a hyphen (pure). 2e.

    `max- imizing` becomes `maximizing`, `func-\\ntion` becomes `function`.
    Stays out of real compounds with three signals, none of them a dictionary:
    the continuation is a function word (`fixed-\\nand random-effects`), the left
    fragment is a compound prefix (`well-\\nknown`), or the document spells the
    hyphenated form intact elsewhere. A soft hyphen is deleted outright.
    """
    text = text.replace("­", "")
    words = set(WORD_RE.findall(text))
    compounds = {
        (m.group("left"), m.group("right"))
        for m in re.finditer(r"(?P<left>[^\W\d_]+)-(?P<right>[^\W\d_]+)", text)
    }

    def join(match: re.Match[str]) -> str:
        left, right = match.group("left"), match.group("right")
        if not (left[-1].islower() and right[0].islower()) or len(left) < 2:
            return match.group(0)
        if right in FUNCTION_WORDS or (left, right) in compounds:
            return match.group(0)
        if left in COMPOUND_PREFIXES and left not in JOINING_PREFIXES and left + right not in words:
            return match.group(0)
        return left + right

    return HYPHEN_BREAK_RE.sub(join, text)


def structure_chunks(text: str, size: int, overlap: int) -> list[str]:
    """Chunks that start at headings and page breaks, windowed past `size` (pure). 2c.

    Each stretch between two boundaries is a chunk; one longer than `size`
    tokens falls back to `chunk_text`'s sliding window, which is also all that
    happens to text with no boundary at all.
    """
    cuts = sorted(
        {0, len(text)}
        | {m.start() for m in HEADING_RE.finditer(text)}
        | {m.end() for m in PAGE_BREAK_RE.finditer(text)}
    )
    encoding = tokenizer()
    chunks: list[str] = []
    for start, end in zip(cuts, cuts[1:], strict=False):
        segment = text[start:end]
        if not segment.strip():
            continue
        if len(encoding.encode(segment, disallowed_special=())) <= size:
            chunks.append(segment)
        else:
            chunks.extend(c.content for c in chunk_text(segment, size, overlap))
    return chunks


def rider_chunks(span: str, size: int, overlap: int) -> list[str]:
    """The span as the riders would chunk it: 2e, then 2c, then 2b (pure)."""
    chunks = structure_chunks(dehyphenate(span), size, overlap)
    return [c for c in chunks if not is_punctuation_dominated(c)]


def reconstruct_span(long_chunks: list[str]) -> str:
    """The span text back from its overlapping 1,300-token chunks (pure).

    `compare_sample` stores the span only as those chunks. Each next chunk
    starts inside the previous one, so the join is where its opening lands.
    """
    span = long_chunks[0]
    for chunk in long_chunks[1:]:
        at = span.rfind(chunk[:200])
        span = span[:at] + chunk if at >= 0 else span + chunk
    return span


#: Fuzzy-matching candidates (PLAN.md "Fuzzy matching"). pg_trgm's defaults for
#: `similarity_threshold` and `word_similarity_threshold`. The relaxed
#: full-text match is the shipped typo fallback's (`cementic.search`).
TRIGRAM_SIMILARITY = 0.3
TRIGRAM_WORD_SIMILARITY = 0.6

#: Sets the fuzzy measurement reads by default: the exact phrases, their
#: perturbations, and the typo'd set the fallbacks exist for.
FUZZY_KINDS = ("phrase", "phrase-reordered", "phrase-dropped", "phrase-typo")

#: Candidate lexical arms, in report order. Each is a rule over a record's
#: stored arms, so adding one is a table row.
FUZZY_VARIANTS = (
    "shipped",
    "trigram similarity",
    "trigram word_similarity",
    "relaxed OR",
    "relaxed OR (fallback)",
)


@dataclass(frozen=True)
class FuzzyRecord:
    """One query's baseline arms and each candidate lexical arm (document keys)."""

    query: str
    gold: str
    kind: str
    vector: list[str]
    lexical: list[str]
    shipped_lead: str
    similarity: list[str]
    word_similarity: list[str]
    relaxed: list[str]


def fuzzy_lexical(record: FuzzyRecord, variant: str) -> list[str]:
    """The lexical arm a variant would hand to fusion for this query (pure).

    The trigram variants are fallbacks and only replace an empty arm; the
    relaxed match is the arm itself, for every query. ``relaxed OR (fallback)``
    is the rule that actually shipped (`search._typo_fallback`): the relaxed
    match, but only where the exact arm came back empty. ``shipped`` is the
    exact arm alone, which is the control every row is paired against -- so its
    own ``changed`` column is 0 by construction, and the shipped rule's fire
    count is the new row's ``changed`` (2026-11-17 audit).
    """
    if variant == "shipped":
        return record.lexical
    if variant == "relaxed OR":
        return record.relaxed
    if variant == "relaxed OR (fallback)":
        return record.lexical or record.relaxed
    fallback = record.similarity if variant == "trigram similarity" else record.word_similarity
    return record.lexical or fallback


def fuzzy_report(
    records: list[FuzzyRecord], depth: int, variants: tuple[str, ...] = FUZZY_VARIANTS
) -> dict[str, dict[str, tuple[float, float, float, int, int, int, int]]]:
    """Per kind, per variant: recall@1, recall@10, MRR, better, worse, changed, fired (pure).

    ``better``/``worse`` pair each query's gold rank against the shipped arm's.
    ``changed`` counts queries whose depth-cut ranking differs at all; ``fired``
    counts queries where this variant handed fusion a different arm.

    The two are not the same, and reporting only the first is how this table
    lied about the shipped rule (2026-11-18 review): a typo query's relaxed
    lexemes mostly hit documents the vector arm already ranked, so the rule
    fires and the ranking does not move. ``shipped`` is the baseline itself, so
    its ``changed`` is 0 by construction; ``relaxed OR (fallback)``'s ``fired``
    is how many queries the shipped fallback actually fires on.
    """
    by_kind: dict[str, list[FuzzyRecord]] = {}
    for record in records:
        by_kind.setdefault(record.kind, []).append(record)
    out: dict[str, dict[str, tuple[float, float, float, int, int, int, int]]] = {}
    for kind, group in by_kind.items():
        base = [
            fused_ranking(r.vector, r.lexical, r.shipped_lead, depth) for r in group
        ]
        rows = {}
        for variant in variants:
            totals = [0.0, 0.0, 0.0]
            better = worse = changed = fired = 0
            for record, shipped in zip(group, base, strict=True):
                arm = fuzzy_lexical(record, variant)
                ranking = fused_ranking(record.vector, arm, record.shipped_lead, depth)
                r1, r10, rr = metrics(ranking, record.gold)
                totals[0] += r1
                totals[1] += r10
                totals[2] += rr
                a, b = gold_rank(ranking, record.gold), gold_rank(shipped, record.gold)
                better += a < b
                worse += a > b
                changed += ranking != shipped
                fired += arm != record.lexical
            n = len(group)
            rows[variant] = (
                totals[0] / n, totals[1] / n, totals[2] / n, better, worse, changed, fired
            )
        out[kind] = rows
    return out


def format_fuzzy(report: dict[str, Any], counts: dict[str, int], depth: int) -> str:
    """Render `fuzzy_report` (pure)."""
    lines = []
    for kind, rows in report.items():
        lines.append(f"\n{kind}  (n={counts[kind]}, depth={depth})")
        lines.append(
            f"  {'lexical arm':<24} {'recall@1':>9} {'recall@10':>10} {'MRR':>7}"
            f" {'better':>7} {'worse':>6} {'changed':>8} {'fired':>6}"
        )
        for variant, (r1, r10, mrr, better, worse, changed, fired) in rows.items():
            lines.append(
                f"  {variant:<24} {r1:>9.3f} {r10:>10.3f} {mrr:>7.3f}"
                f" {better:>7} {worse:>6} {changed:>8} {fired:>6}"
            )
    return "\n".join(lines)


def rider_verdict(title: tuple[int, int, float], phrase: tuple[int, int, float]) -> bool:
    """The pre-registered rider rule over two recall@1 results (pure).

    Each result is `paired_at_1`'s (better, worse, p) against the control.
    Pass when one kind gains (more recall@1 wins than losses, sign test
    p < 0.01) and the other does not lose (no more recall@1 losses than wins).
    """
    def gains(result: tuple[int, int, float]) -> bool:
        return result[0] > result[1] and result[2] < RIDER_P

    def loses(result: tuple[int, int, float]) -> bool:
        return result[1] > result[0]

    return (gains(title) and not loses(phrase)) or (gains(phrase) and not loses(title))


def rider_census(spans: list[str]) -> dict[str, int]:
    """How much each rider has to act on across the spans (pure)."""
    census = {
        "spans": len(spans),
        "markdown heading lines": sum(len(HEADING_RE.findall(s)) for s in spans),
        "spans with a heading": sum(bool(HEADING_RE.search(s)) for s in spans),
        "page-break lines": sum(len(PAGE_BREAK_RE.findall(s)) for s in spans),
        "form feeds anywhere": sum(s.count("\f") for s in spans),
        "line-break hyphens": sum(len(HYPHEN_BREAK_RE.findall(s)) for s in spans),
        "line-break hyphens joined": sum(
            len(HYPHEN_BREAK_RE.findall(s)) - len(HYPHEN_BREAK_RE.findall(dehyphenate(s)))
            for s in spans
        ),
        "soft hyphens": sum(s.count("­") for s in spans),
    }
    return census


# --------------------------------------------------------------------------
# Corpus probes (shell)
# --------------------------------------------------------------------------


def matching_document_ids(conn: Connection, query: str, limit: int) -> list[int]:
    """Document ids of up to `limit` chunks matching `query`, GIN-driven.

    Deliberately *not* ``select distinct document_id ... limit n``. Measured
    2026-09-06 (notes/probe_hybrid_retrieval.py): that form makes the planner
    walk the document index in document order and apply the text match as a
    filter, never touching the GIN index -- 8 s+ for a token that matches
    nothing. Letting the text predicate drive an inner LIMIT gives a bitmap
    index scan instead.
    """
    rows = conn.execute(
        text(
            "select document_id from ("
            "  select document_id from chunks_v2 "
            f"  where to_tsvector('{LEXICAL_TEXT_CONFIG}', content) "
            f"        @@ plainto_tsquery('{LEXICAL_TEXT_CONFIG}', :q) "
            "  limit :lim"
            ") c"
        ),
        {"q": query, "lim": limit},
    ).fetchall()
    return [row[0] for row in rows]


def is_known_item(conn: Connection, query: str, gold_id: int) -> bool:
    """Whether `query` identifies `gold_id` narrowly enough to be scorable.

    Two conditions, both necessary. The match set must be small, or the query
    has many right answers. And the gold document must be in it, or the query
    is unanswerable and would score every system zero -- which looks like a
    finding and is an artefact of the query set.
    """
    distinct = set(matching_document_ids(conn, query, MATCH_PROBE_ROWS))
    return 0 < len(distinct) <= MAX_MATCHING_DOCUMENTS and gold_id in distinct


def sample_documents(
    conn: Connection, collection: str, rng: random.Random, *, ordered: bool = False
) -> list[tuple[int, str]]:
    """Every live document in the collection, shuffled.

    `ordered` sorts by id before the shuffle. Without it the row order is
    whatever the heap returns, so a seed alone does not fix the draw; the A3
    kinds ask for it, the legacy kinds keep the query they were drawn with.
    """
    rows = conn.execute(
        text(
            "select id, source_path from source_documents "
            "where collection = :col and status <> 'deleted'"
            + (" order by id" if ordered else "")
        ),
        {"col": collection},
    ).fetchall()
    docs = [(row[0], row[1]) for row in rows]
    rng.shuffle(docs)
    return docs


def build_rare_token_set(conn: Connection, docs: list[tuple[int, str]], n: int) -> list[Query]:
    """Set A: a rare capitalised token, answered by the document it came from.

    Candidates are sorted longest-first. Measured 2026-09-06: "Hochreiter"
    appears in 1,697 documents and "Kalman" in 1,051, so ordinary capitalised
    words are nowhere near rare enough and testing them in random order wastes
    the budget. Long tokens are where names, identifiers and equation labels
    are.
    """
    out: list[Query] = []
    tried = 0
    for doc_id, source_path in docs:
        if len(out) >= n:
            break
        chunks = conn.execute(
            text(
                "select content from chunks_v2 where document_id = :d "
                "order by chunk_index, id limit 8"
            ),
            {"d": doc_id},
        ).fetchall()
        candidates: set[str] = set()
        for (chunk,) in chunks:
            candidates.update(t for t in TOKEN_RE.findall(chunk) if t not in STOPWORDS)
        for token in sorted(candidates, key=len, reverse=True)[:10]:
            tried += 1
            if is_known_item(conn, token, doc_id):
                out.append(Query(query=token, gold=document_key(source_path), kind="rare-token"))
                break
    print(f"  rare-token: tried {tried} candidates -> accepted {len(out)}", flush=True)
    return out


def build_title_set(conn: Connection, docs: list[tuple[int, str]], n: int) -> list[Query]:
    """Set B: the document's own title, answered by that document.

    No corpus probe: a title is a known-item query by construction. The
    four-word floor drops filenames that are bare identifiers.
    """
    out: list[Query] = []
    for _doc_id, source_path in docs:
        if len(out) >= n:
            break
        title = title_from_path(source_path)
        if len(title.split()) >= 4:
            out.append(Query(query=title, gold=document_key(source_path), kind="title"))
    print(f"  title: accepted {len(out)}", flush=True)
    return out


def build_phrase_set(conn: Connection, docs: list[tuple[int, str]], n: int) -> list[Query]:
    """Set E: a multi-word phrase from the body, answered by its own document.

    The bucket nothing has measured. Set A asks for a token a lexical index
    always wins; set B asks for a title a vector index always wins. A phrase
    sits between them, which is where `ts_rank`'s ranking quality -- as opposed
    to its recall -- should first become visible.
    """
    out: list[Query] = []
    tried = 0
    for doc_id, source_path in docs:
        if len(out) >= n:
            break
        chunks = conn.execute(
            text(
                "select content from chunks_v2 where document_id = :d "
                "order by chunk_index, id offset 2 limit 6"
            ),
            {"d": doc_id},
        ).fetchall()
        candidates: list[str] = []
        for (chunk,) in chunks:
            candidates.extend(phrase_candidates(chunk))
        for phrase in candidates[:12]:
            tried += 1
            if is_known_item(conn, phrase, doc_id):
                out.append(Query(query=phrase, gold=document_key(source_path), kind="phrase"))
                break
    print(f"  phrase: tried {tried} candidates -> accepted {len(out)}", flush=True)
    return out


def matches_document(conn: Connection, query: str, doc_id: int) -> bool:
    """Whether `query` is an exact full-text match for any chunk of `doc_id`.

    The lexical arm's own predicate (`to_tsvector @@ plainto_tsquery`, as in
    `vector_store`), asked of one document. `is_known_item` cannot answer this
    for the A3 kinds: it reads at most `MATCH_PROBE_ROWS` matching chunks, so a
    gold that matches but sits past the probe would look like a non-match.
    """
    return bool(
        conn.execute(
            text(
                "select exists (select 1 from chunks_v2 where document_id = :d "
                f"and to_tsvector('{LEXICAL_TEXT_CONFIG}', content) "
                f"@@ plainto_tsquery('{LEXICAL_TEXT_CONFIG}', :q))"
            ),
            {"d": doc_id, "q": query},
        ).scalar()
    )


def lexical_arm_can_reach(conn: Connection, query: str, doc_id: int) -> bool:
    """Whether the shipped lexical arm can return `doc_id` for `query` (shell).

    True when a chunk of the document matches the exact `plainto_tsquery`, or
    the relaxed tsquery the typo fallback builds (`Searcher._typo_fallback`:
    the query's lexemes, then `search.relaxed_tsquery` at `RELAXED_TERM_SHARE`).
    Deliberately conservative: the fallback only fires when the whole exact arm
    comes back empty, but this answers True whenever the relaxed form matches
    the gold, so a kind built on "the lexical arm cannot return the gold" never
    leans on another document happening to match. For one or two lexemes the
    relaxed form needs all of them, so it equals the exact one; past
    `RELAXED_MAX_TERMS` the fallback is skipped and only the exact form counts.
    """
    if matches_document(conn, query, doc_id):
        return True
    lexemes = [
        row[0]
        for row in conn.execute(
            text(f"select lexeme from unnest(to_tsvector('{LEXICAL_TEXT_CONFIG}', :q))"),
            {"q": query},
        ).fetchall()
    ]
    tsquery = relaxed_tsquery(lexemes, RELAXED_TERM_SHARE)
    if tsquery is None:
        return False
    return bool(
        conn.execute(
            text(
                "select exists (select 1 from chunks_v2 where document_id = :d "
                f"and to_tsvector('{LEXICAL_TEXT_CONFIG}', content) "
                "@@ CAST(:tsq AS tsquery))"
            ),
            {"d": doc_id, "tsq": tsquery},
        ).scalar()
    )


def document_chunks(
    conn: Connection, doc_id: int, *, offset: int = 0, limit: int = 8
) -> list[str]:
    """Chunk texts of one document in order (shell)."""
    rows = conn.execute(
        text(
            "select content from chunks_v2 where document_id = :d "
            "order by chunk_index, id offset :o limit :n"
        ),
        {"d": doc_id, "o": offset, "n": limit},
    ).fetchall()
    return [row[0] for row in rows]


def build_identifier_set(conn: Connection, docs: list[tuple[int, str]], n: int) -> list[Query]:
    """`identifier-split`: `InstantNGP` typed as `instant ngp` (shell).

    Accepted when the identifier itself is a known item for the document (so
    the document holds it and nothing else does) and the shipped lexical arm
    cannot reach the document with the typed form (`lexical_arm_can_reach`:
    neither the exact match nor the typo fallback's relaxed one). The second
    predicate is the reverse of `is_known_item`'s.
    """
    out: list[Query] = []
    tried = 0
    for doc_id, source_path in docs:
        if len(out) >= n:
            break
        candidates: set[str] = set()
        for chunk in document_chunks(conn, doc_id, limit=IDENTIFIER_CHUNKS):
            candidates.update(identifier_candidates(chunk))
        for token in sorted(candidates, key=lambda t: (-len(t), t))[:10]:
            typed = split_identifier(token)
            if typed is None:
                continue
            tried += 1
            if is_known_item(conn, token, doc_id) and not lexical_arm_can_reach(
                conn, typed, doc_id
            ):
                out.append(
                    Query(query=typed, gold=document_key(source_path), kind="identifier-split")
                )
                break
    print(f"  identifier-split: tried {tried} candidates -> accepted {len(out)}", flush=True)
    return out


def build_typo_one_set(
    conn: Connection, docs: list[tuple[int, str]], n: int, seed: int
) -> list[Query]:
    """`typo-1word`: a rare token with one slip, whose clean form is a known item (shell).

    The lexical arm must not reach the gold with the typo (`lexical_arm_can_reach`),
    or it is not a typo as far as the lexical arm can tell.
    """
    out: list[Query] = []
    tried = 0
    for doc_id, source_path in docs:
        if len(out) >= n:
            break
        candidates: set[str] = set()
        for chunk in document_chunks(conn, doc_id):
            candidates.update(
                t for t in TOKEN_RE.findall(chunk) if t not in STOPWORDS and len(t) > TYPO_MIN_WORD
            )
        for token in sorted(candidates, key=lambda t: (-len(t), t))[:10]:
            tried += 1
            if not is_known_item(conn, token, doc_id):
                continue
            damaged = corrupt_word(token, random.Random(f"{seed}:typo-1word:{token}"))
            if damaged is not None and not lexical_arm_can_reach(conn, damaged, doc_id):
                out.append(
                    Query(query=damaged, gold=document_key(source_path), kind="typo-1word")
                )
                break
    print(f"  typo-1word: tried {tried} candidates -> accepted {len(out)}", flush=True)
    return out


def build_typo_two_set(
    conn: Connection, docs: list[tuple[int, str]], n: int, seed: int
) -> list[Query]:
    """`typo-2word`: a two-word known item with one word slipped (shell)."""
    out: list[Query] = []
    tried = 0
    for doc_id, source_path in docs:
        if len(out) >= n:
            break
        candidates: list[str] = []
        for chunk in document_chunks(conn, doc_id, offset=2, limit=6):
            candidates.extend(two_word_candidates(chunk))
        for pair in sorted(set(candidates), key=lambda p: (-len(p), p))[:12]:
            tried += 1
            if not is_known_item(conn, pair, doc_id):
                continue
            damaged = corrupt_phrase(pair, random.Random(f"{seed}:typo-2word:{pair}"))
            if damaged is not None and not lexical_arm_can_reach(conn, damaged, doc_id):
                out.append(
                    Query(query=damaged, gold=document_key(source_path), kind="typo-2word")
                )
                break
    print(f"  typo-2word: tried {tried} candidates -> accepted {len(out)}", flush=True)
    return out


def attested_elsewhere(conn: Connection, word: str, doc_id: int) -> bool:
    """Whether a document other than `doc_id` matches `word` lexically (shell)."""
    return any(d != doc_id for d in matching_document_ids(conn, word, MATCH_PROBE_ROWS))


def resolve_break_joins(
    conn: Connection, raw: str, doc_id: int
) -> frozenset[tuple[str, str]] | None:
    """Which of `raw`'s breaks are real compounds, by what other documents spell (shell).

    For each break `break_joins` lists, the joined form (`maximizing`) and the
    hyphenated one (`physics-constrained`) are each looked up in documents
    other than the gold, which holds only the broken form. Exactly one attested
    decides it; neither or both is a guess, and the candidate is refused (None).
    Returns the breaks to keep hyphenated, for `normalize_mangled`.
    """
    compounds: set[tuple[str, str]] = set()
    for left, right in break_joins(raw):
        joined = attested_elsewhere(conn, left + right, doc_id)
        hyphenated = attested_elsewhere(conn, f"{left}-{right}", doc_id)
        if joined == hyphenated:
            return None
        if hyphenated:
            compounds.add((left, right))
    return frozenset(compounds)


def build_unmatchable_set(conn: Connection, docs: list[tuple[int, str]], n: int) -> list[Query]:
    """`phrase-unmatchable`: a phrase the stored text spells in a way FTS cannot match (shell).

    Three database predicates, all on the clean phrase a person types:
    the raw span as stored matches the gold (the phrase really is in its text),
    the lexical arm cannot reach the gold with the clean phrase (neither the
    exact match nor the typo fallback's relaxed one, which a long phrase with
    one mangled word would otherwise satisfy), and at most
    `MAX_MATCHING_DOCUMENTS` other documents match it, so a different
    legitimate answer does not turn recall@1 into noise.
    """
    out: list[Query] = []
    tried = 0
    for doc_id, source_path in docs:
        if len(out) >= n:
            break
        rows = conn.execute(
            text(
                "select content from ("
                "  select content, chunk_index, id from chunks_v2 where document_id = :d "
                "  order by chunk_index, id offset 2 limit :scan"
                ") c where content ~ :pat order by chunk_index, id limit 10"
            ),
            {"d": doc_id, "scan": MANGLE_SCAN_CHUNKS, "pat": MANGLE_SQL_RE},
        ).fetchall()
        candidates: list[tuple[str, str]] = []
        for (chunk,) in rows:
            candidates.extend(mangled_phrase_candidates(chunk))
        for raw, _joined in candidates[:12]:
            tried += 1
            compounds = resolve_break_joins(conn, raw, doc_id)
            if compounds is None:
                continue
            clean = normalize_mangled(raw, compounds)
            if not matches_document(conn, raw, doc_id) or lexical_arm_can_reach(
                conn, clean, doc_id
            ):
                continue
            others = set(matching_document_ids(conn, clean, MATCH_PROBE_ROWS))
            if len(others) <= MAX_MATCHING_DOCUMENTS:
                out.append(
                    Query(query=clean, gold=document_key(source_path), kind="phrase-unmatchable")
                )
                break
    print(f"  phrase-unmatchable: tried {tried} candidates -> accepted {len(out)}", flush=True)
    return out


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------


def command_build(args: argparse.Namespace) -> int:
    try:
        kinds = parse_kinds(args.kinds)
        draw = {"n": args.n, "collection": args.collection}
        out = Path(args.out) if args.out else default_output(kinds, args.seed, **draw)
        out = out.expanduser()
        check_output_path(out, kinds, args.seed, **draw)
        # The default A3 file is untracked: overwriting it silently would lose
        # its paraphrases and the SHA-256 PLAN.md records. Naming it is consent.
        if not args.out and out.exists() and not is_control_build(kinds, args.seed, **draw):
            raise ValueError(
                f"{out} already exists and holds a built set; pass -o {out} to replace "
                "it (which also replaces its paraphrase titles and key, or removes them "
                "when --kinds has no paraphrase), or -o another path"
            )
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 1
    seed = args.seed
    hard = any(k in HARD_KINDS for k in kinds)
    config = guarded_config()
    engine = get_engine(config.database.url)
    rng = random.Random(seed)
    t0 = time.perf_counter()

    with engine.connect() as conn:
        docs = sample_documents(conn, args.collection, rng, ordered=hard)
        if not docs:
            print(f"no live documents in collection {args.collection!r}", file=sys.stderr)
            return 1
        print(f"corpus: {len(docs)} live documents in {args.collection!r}", flush=True)
        # The gold label is a filename, so two documents sharing one makes a
        # gold that matches both and silently inflates every score. Refuse
        # rather than write a set nobody can trust.
        keys = [document_key(path) for _id, path in docs]
        if len(set(keys)) != len(keys):
            dupes = sorted({k for k in keys if keys.count(k) > 1})
            print(
                f"refusing to build: {len(dupes)} filename(s) are not unique in "
                f"{args.collection!r}, e.g. {dupes[:3]}",
                file=sys.stderr,
            )
            return 1
        queries: list[Query] = []
        if "rare-token" in kinds:
            queries += build_rare_token_set(conn, docs, args.n)
        titles: list[Query] = []
        if {"title", "title-dropped", "title-reordered", "paraphrase"} & set(kinds):
            titles = build_title_set(conn, docs, args.n)
        if "title" in kinds:
            queries += titles
        if "phrase" in kinds:
            queries += build_phrase_set(conn, docs, args.n)
        if "identifier-split" in kinds:
            queries += build_identifier_set(conn, docs, args.n)
        if "typo-1word" in kinds:
            queries += build_typo_one_set(conn, docs, args.n, seed)
        if "typo-2word" in kinds:
            queries += build_typo_two_set(conn, docs, args.n, seed)
        if "phrase-unmatchable" in kinds:
            queries += build_unmatchable_set(conn, docs, args.n)
        variants = title_variant_queries(titles, seed)
        queries += [q for q in variants if q.kind in kinds]

    # Recorded for provenance only: `score --depth` decides the depth a run
    # measures at, because one query set is scored at several.
    report = write_query_set(out, args.collection, seed, queries)
    titles_path, key_path = paraphrase_paths(out)
    if "paraphrase" not in kinds:
        # A rebuild without `paraphrase` leaves no titles or key from an earlier
        # build beside the new file, where `paraphrase` would pair them with it.
        for stale in (titles_path, key_path):
            if stale.exists():
                stale.unlink()
                print(f"removed stale {stale}", flush=True)
    else:
        titles_payload, key = paraphrase_files(titles)
        titles_path.write_text(json.dumps(titles_payload, indent=2) + "\n")
        key_path.write_text(json.dumps(key, indent=2, sort_keys=True) + "\n")
        print(
            f"\nblind-agent input (titles only): {titles_path}\n"
            f"key (keep it from the agent):    {key_path}",
            flush=True,
        )
    print(f"\nwrote {len(queries)} queries in {time.perf_counter() - t0:.0f}s", flush=True)
    print_build_report(out, report)
    return 0


def command_perturb(args: argparse.Namespace) -> int:
    """Add the perturbed sets to an existing query file, in place.

    No corpus access: this rewrites queries that are already checked in, which
    is what keeps the verbatim sets byte-identical across the edit. It is
    idempotent -- the derived kinds are dropped and regenerated, so running it
    twice does not perturb the perturbations.
    """
    path = Path(args.queries).expanduser()
    payload = json.loads(path.read_text())
    queries = [Query(**q) for q in payload["queries"]]

    original = [q for q in queries if q.kind not in PERTURBED_KINDS]
    derived = perturbed_queries(original)
    sources = sum(1 for q in original if q.kind == "phrase")
    if not sources:
        print(f"no 'phrase' queries in {path}; nothing to derive from", file=sys.stderr)
        return 1

    for kind in PERTURBED_KINDS:
        got = sum(1 for q in derived if q.kind == kind)
        print(f"  {kind}: {got}/{sources} derived", flush=True)

    payload["perturb_seed"] = PERTURB_SEED
    payload["queries"] = [asdict(q) for q in original + derived]
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"\nwrote {len(payload['queries'])} queries to {path}", flush=True)
    return 0


def paraphrase_paths(out: Path) -> tuple[Path, Path]:
    """(titles-only input, id -> gold key) beside a query file."""
    return (
        out.with_name(f"{out.stem}.paraphrase-titles.json"),
        out.with_name(f"{out.stem}.paraphrase-key.json"),
    )


def command_paraphrase(args: argparse.Namespace) -> int:
    """Add the blind agent's paraphrases to a query file, in place.

    No corpus access. Idempotent: the `paraphrase` kind is dropped and
    regenerated, so a second answer file replaces the first.
    """
    path = Path(args.queries).expanduser()
    titles_path, key_path = paraphrase_paths(path)
    if args.key:
        key_path = Path(args.key).expanduser()
    if args.titles:
        titles_path = Path(args.titles).expanduser()
    payload = json.loads(path.read_text())
    key = json.loads(key_path.read_text())
    titles_payload = json.loads(titles_path.read_text())
    answers = json.loads(Path(args.answers).expanduser().read_text())

    try:
        queries, problems = paraphrase_queries(key, titles_payload, answers)
    except ValueError as error:
        print(f"refusing: {error}", file=sys.stderr)
        return 1
    for problem in problems:
        print(f"  rejected {problem}", file=sys.stderr)
    total = len(key["gold"])
    print(f"  paraphrase: {len(queries)}/{total} accepted, {len(problems)} rejected", flush=True)
    if not queries:
        return 1
    payload["queries"] = [q for q in payload["queries"] if q["kind"] != "paraphrase"] + [
        asdict(q) for q in queries
    ]
    report = dump_query_payload(path, payload)
    print_build_report(path, report)
    return 0


def print_build_report(path: Path, report: dict[str, Any]) -> None:
    """The three facts PLAN.md records for a query file: SHA-256, seed, counts."""
    print(f"\nfile    {path}")
    print(f"sha256  {report['sha256']}")
    print(f"seed    {report['seed']}")
    for kind, count in report["counts"].items():
        print(f"  {kind}: {count}")


def command_score(args: argparse.Namespace) -> int:
    payload = json.loads(Path(args.queries).expanduser().read_text())
    queries = [Query(**q) for q in payload["queries"]]
    collection = payload["collection"]

    config = guarded_config()
    if args.lexical_pool is not None:
        config.search.lexical_candidate_pool = args.lexical_pool
    searcher = Searcher(config)
    t0 = time.perf_counter()
    if args.ranks_out and inside_repo(Path(args.ranks_out)):
        print("--ranks-out holds query text: write it outside the repository", file=sys.stderr)
        return 1

    by_kind: dict[str, list[tuple[int, Query]]] = {}
    for position, query in enumerate(queries):
        by_kind.setdefault(query.kind, []).append((position, query))
    ranks = [float(UNRANKED)] * len(queries)
    print(f"lexical variant: {args.variant}", flush=True)

    overall: dict[str, tuple[float, float, float]] = {}
    with swapped_lexical_sql(args.variant):
        for kind, group in by_kind.items():
            totals = [0, 0, 0.0]
            for i, (position, query) in enumerate(group, start=1):
                ranked = deduplicate(
                    [
                        document_key(r["source_path"])
                        for r in searcher.search(
                            query.query, top_k=args.depth, collections=[collection]
                        )
                    ]
                )
                ranks[position] = gold_rank(ranked, query.gold)
                r1, r10, mrr = metrics(ranked, query.gold)
                totals[0] += r1
                totals[1] += r10
                totals[2] += mrr
                if i % 25 == 0:
                    print(
                        f"  {kind}: {i}/{len(group)} ({time.perf_counter() - t0:.0f}s)", flush=True
                    )
            n = len(group)
            overall[kind] = (totals[0] / n, totals[1] / n, totals[2] / n)
            print(format_table(kind, {"search": overall[kind]}, n, args.depth), flush=True)

    if args.ranks_out:
        out = Path(args.ranks_out).expanduser()
        write_rank_file(
            out,
            variant=args.variant,
            queries=args.queries,
            depth=args.depth,
            lexical_pool=config.search.lexical_candidate_pool,
            records=rank_records(queries, ranks),
        )
        print(f"wrote per-query ranks to {out}")

    print(f"\ntotal {time.perf_counter() - t0:.0f}s at depth {args.depth}", flush=True)
    if args.json:
        print(json.dumps({"depth": args.depth,
                          "sets": {k: {"recall@1": v[0], "recall@10": v[1], "mrr": v[2]}
                                   for k, v in overall.items()}}, indent=2, sort_keys=True))
    return 0


def command_arms(args: argparse.Namespace) -> int:
    payload = json.loads(Path(args.queries).expanduser().read_text())
    queries = [Query(**q) for q in payload["queries"]]
    collection = payload["collection"]

    config = guarded_config()
    if not config.search.hybrid:
        print("search.hybrid is off: there is no lexical arm to ablate", file=sys.stderr)
        return 1
    searcher = Searcher(config)
    arm_limit = arm_fetch_limit(PRODUCTION_DEPTH)
    t0 = time.perf_counter()

    records: list[dict[str, Any]] = []
    for i, query in enumerate(queries, start=1):
        candidates = searcher.candidates(
            query.query, top_k=PRODUCTION_DEPTH, collections=[collection]
        )
        vector, lexical = split_arms(candidates)
        records.append(
            asdict(
                ArmRecord(
                    query=query.query,
                    gold=query.gold,
                    kind=query.kind,
                    vector=[document_key(r["source_path"]) for r in vector],
                    lexical=[document_key(r["source_path"]) for r in lexical],
                    shipped_lead=(
                        "lexical"
                        if searcher.lexical_should_lead(query.query, [collection])
                        else "vector"
                    ),
                )
            )
        )
        if i % 30 == 0:
            print(f"  {i}/{len(queries)} ({time.perf_counter() - t0:.0f}s)", flush=True)

    out = Path(args.out).expanduser()
    out.write_text(
        json.dumps(
            {"queries": args.queries, "arm_limit": arm_limit, "records": records}, indent=1
        )
    )
    print(f"wrote {len(records)} records to {out} in {time.perf_counter() - t0:.0f}s")
    return 0


def command_ablate(args: argparse.Namespace) -> int:
    # One cache per query file (`arms -q`); A5's rule pools every set, so
    # several caches are read into one verdict. With more than one, each kind
    # is labelled `<n>:<cache stem>:<kind>`, numbered by position so two
    # same-named caches' `title` sets stay two; no query set may come twice
    # (`pooling_overlap`, by content, since recorded paths are as typed).
    caches = [Path(a).expanduser() for a in (args.arms or [DEFAULT_ARMS_CACHE])]
    records: list[ArmRecord] = []
    contents: list[frozenset[tuple[str, ...]]] = []
    for n, cache in enumerate(caches, start=1):
        payload = json.loads(cache.read_text())
        contents.append(
            frozenset((r["query"], r["gold"], r["kind"]) for r in payload["records"])
        )
        # The cached lists are exactly what `search` fuses only at a depth
        # whose per-arm fetch limit is the one they were fetched at.
        if arm_fetch_limit(args.depth) != payload["arm_limit"]:
            print(
                f"{cache}: depth {args.depth} fetches {arm_fetch_limit(args.depth)} per arm; "
                f"the cache holds {payload['arm_limit']}. Re-run `arms` for this depth.",
                file=sys.stderr,
            )
            return 1
        for r in payload["records"]:
            record = ArmRecord(**r)
            if len(caches) > 1:
                record = replace(record, kind=f"{n}:{cache.stem}:{record.kind}")
            records.append(record)
    try:
        shared = pooling_overlap(contents)
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 1
    if shared:
        print(format_overlap(shared, contents))
    for kind, rows in ablation(records, args.depth).items():
        n = sum(1 for r in records if r.kind == kind)
        print(format_ablation(kind, rows, n, args.depth))
    tie_rows_by_kind = tiebreak_comparison(records, args.depth)
    for kind, tie_rows in tie_rows_by_kind.items():
        print(format_tiebreak_comparison(kind, tie_rows))
    if args.depth == RULE_CUTOFF:
        print(f"\nA5 {format_verdict(a5_verdict(tie_rows_by_kind))}")
    else:
        print(f"\nA5 rule not read: it is defined at depth {RULE_CUTOFF}, not {args.depth}")
    leads = sum(1 for r in records if r.shipped_lead == "lexical")
    print(f"\nshipped routing gave rank 1 to the lexical arm for {leads}/{len(records)} queries")
    return 0


def compare_sample(
    conn: Connection, collection: str, n: int, rng: random.Random
) -> dict[str, Any]:
    """Draw papers, their stored span chunks and vectors, and the queries.

    Returns plain JSON-able data so the sample is written once and every model,
    including one run days later, embeds exactly the same text.
    """
    revision = active_revision(conn, collection)
    table = vector_table_name(int(revision.embedding_profile_id))
    fetched = conn.execute(
        text(
            "select sd.id, sd.source_path, ed.artifact_path from source_documents sd "
            "join extracted_documents ed on ed.document_id = sd.id "
            "and ed.extractor_profile_id = :ex and ed.status = 'done' "
            "where sd.collection = :c and sd.status <> 'deleted' "
            "and ed.artifact_path is not null"
        ),
        {"c": collection, "ex": revision.extractor_profile_id},
    ).fetchall()
    candidates = sorted(tuple(row) for row in fetched)
    rng.shuffle(candidates)

    first, last = SPAN_SKIP_CHUNKS, SPAN_SKIP_CHUNKS + SPAN_CHUNKS - 1
    start, end = span_token_range(
        STORED_CHUNK_SIZE, STORED_CHUNK_OVERLAP, SPAN_SKIP_CHUNKS, SPAN_CHUNKS
    )
    encoding = tokenizer()
    papers: list[dict[str, Any]] = []
    misaligned = 0
    for document_id, source_path, artifact in candidates:
        if len(papers) == n:
            break
        rows = conn.execute(
            text(
                "select c.chunk_index, c.content, ev.embedding::text as vector "
                f"from {table} ev join chunks_v2 c on c.id = ev.chunk_id "
                "where c.document_id = :d and ev.collection = :c "
                "and ev.chunk_profile_id = :cp and ev.extractor_profile_id = :ex "
                "and c.chunk_index between :first and :last order by c.chunk_index"
            ),
            {
                "d": document_id, "c": collection, "cp": revision.chunk_profile_id,
                "ex": revision.extractor_profile_id, "first": first, "last": last,
            },
        ).fetchall()
        if [r.chunk_index for r in rows] != list(range(first, last + 1)):
            continue
        try:
            body = read_extracted_text(Path(artifact))
        except OSError:
            continue
        # Encoded exactly as `chunk_text` encodes, special-token spellings
        # included as plain text, so the span's token offsets are its offsets.
        tokens = encoding.encode(body, disallowed_special=())
        if len(tokens) < end:
            continue
        # The stored chunks must be what chunking this artifact produces now,
        # or the control arm scores vectors of different text.
        rechunked = chunk_text(body, STORED_CHUNK_SIZE, STORED_CHUNK_OVERLAP)
        if rechunked[first].content != rows[0].content:
            misaligned += 1
            continue
        phrases = phrase_candidates(rows[SPAN_CHUNKS // 2].content)
        # Byte-level decode; a character cut at either edge is dropped rather
        # than rendered as U+FFFD.
        span = encoding.decode_bytes(tokens[start:end]).decode("utf-8", "ignore")
        papers.append(
            {
                "id": document_id,
                "title": title_from_path(source_path),
                "phrase": rng.choice(phrases) if phrases else None,
                "short": [r.content for r in rows],
                "stored": [[float(v) for v in r.vector.strip("[]").split(",")] for r in rows],
                "long": [c.content for c in chunk_text(span, LONG_CHUNK_SIZE, LONG_CHUNK_OVERLAP)],
            }
        )
    if misaligned > max(len(papers) // 20, 5):
        raise SystemExit(
            f"{misaligned} papers' stored chunks differ from a re-chunk of their artifact; "
            "the chunk profile no longer matches STORED_CHUNK_SIZE/OVERLAP"
        )
    return {"collection": collection, "papers": papers, "misaligned": misaligned}


def server_argv(config: Config, spec: ModelSpec, port: int, models_dir: Path) -> list[str]:
    """The live daemon's binary and environment, serving `spec` on `port`.

    Taken from the configured `daemon_command` up to the executable, so every
    model runs on the build the corpus was indexed with.
    """
    prefix: list[str] = []
    for part in config.llama_cpp.daemon_command:
        prefix.append(part)
        if part.endswith("llama-server"):
            break
    else:
        prefix = ["llama-server"]
    return prefix + [
        "--host", "127.0.0.1", "--port", str(port),
        "--model", str(models_dir / spec.gguf), "--embeddings",
        "--pooling", spec.pooling,
        "--ctx-size", str(spec.ctx), "--batch-size", str(spec.ctx),
        "--ubatch-size", str(spec.ctx), "--n-gpu-layers", "99",
    ]


def _post_embeddings(url: str, texts: list[str]) -> tuple[list[list[float]], int]:
    request = urllib.request.Request(
        f"{url}/v1/embeddings",
        data=json.dumps({"input": texts}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=900) as response:
        payload = json.load(response)
    rows = sorted(payload["data"], key=lambda r: r.get("index", 0))
    used = int(payload.get("usage", {}).get("prompt_tokens", 0))
    return [row["embedding"] for row in rows], used


def embed_all(
    url: str, texts: list[str], label: str
) -> tuple[list[list[float] | None], int, float]:
    """Vectors (None where refused), prompt tokens, and seconds spent."""
    out: list[list[float] | None] = []
    tokens, began = 0, time.perf_counter()
    for i in range(0, len(texts), 16):
        batch = texts[i : i + 16]
        try:
            vectors, used = _post_embeddings(url, batch)
            out.extend(vectors)
            tokens += used
        except Exception:
            for one in batch:
                try:
                    vectors, used = _post_embeddings(url, [one])
                    out.extend(vectors)
                    tokens += used
                except Exception:
                    out.append(None)
        if (i // 16) % 25 == 24:
            elapsed = time.perf_counter() - began
            print(
                f"    {label}: {len(out)}/{len(texts)} ({elapsed:.0f}s, "
                f"{tokens / elapsed:.0f} tok/s)",
                flush=True,
            )
    return out, tokens, time.perf_counter() - began


@contextlib.contextmanager
def serving(config: Config, spec: ModelSpec, out_dir: Path, port: int) -> Iterator[str]:
    """Run `spec`'s llama-server for the block and yield its base URL."""
    models_dir = Path(config.llama_cpp.model_path).expanduser().parent
    log = out_dir / f"server-{spec.name}.log"
    with log.open("w") as handle:
        server = subprocess.Popen(
            server_argv(config, spec, port, models_dir), stdout=handle, stderr=subprocess.STDOUT
        )
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(180):
            try:
                with urllib.request.urlopen(f"{url}/health", timeout=2) as response:
                    if response.status == 200:
                        break
            except Exception:
                pass
            if server.poll() is not None:
                raise SystemExit(f"{spec.name}: server exited; see {log}")
            time.sleep(1)
        else:
            raise SystemExit(f"{spec.name}: server not ready in 180s; see {log}")
        yield url
    finally:
        server.terminate()
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            server.kill()


def run_model(
    config: Config, spec: ModelSpec, sample: dict[str, Any], out_dir: Path, port: int
) -> None:
    """Embed every text this model needs, resuming from whatever is cached.

    Each finished step is written to a partial file at once, so a run killed
    mid-model -- one was, by memory pressure from other work on the machine --
    loses at most the step in flight. The final file appears only when every
    step is done, and it is what scoring reads.
    """
    cache = out_dir / f"{spec.name}.json"
    if cache.exists():
        print(f"  {spec.name}: cached", flush=True)
        return
    partial = out_dir / f"{spec.name}.partial.json"
    result: dict[str, Any] = (
        json.loads(partial.read_text()) if partial.exists()
        else {"model": spec.name, "gguf": spec.gguf}
    )
    with serving(config, spec, out_dir, port) as url:
        papers = sample["papers"]
        for kind in ("title", "phrase"):
            if f"q_{kind}" in result:
                continue
            texts = [format_for(spec, p[kind], query=True) for p in papers if p[kind]]
            result[f"q_{kind}"], _, _ = embed_all(url, texts, f"{spec.name} {kind} queries")
            partial.write_text(json.dumps(result))
        # A 512-token window cannot hold the long chunks; the stored model only
        # ever runs at the stored granularity.
        granularities = ("short",) if spec.ctx < 1024 else ("short", "long")
        for granularity in granularities:
            if granularity in result:
                print(f"  {spec.name} {granularity}: cached", flush=True)
                continue
            texts = [format_for(spec, c, query=False) for p in papers for c in p[granularity]]
            vectors, tokens, seconds = embed_all(url, texts, f"{spec.name} {granularity}")
            result[granularity] = vectors
            result[f"{granularity}_tokens"] = tokens
            result[f"{granularity}_seconds"] = seconds
            refused = sum(v is None for v in vectors)
            print(
                f"  {spec.name} {granularity}: {len(texts)} chunks, {tokens} tokens in "
                f"{seconds:.0f}s ({tokens / seconds:.0f} tok/s), {refused} refused",
                flush=True,
            )
            partial.write_text(json.dumps(result))
        partial.rename(cache)



def score_arm(
    # `np` is the numpy module, imported lazily by the caller; `Any` because
    # numpy is not a declared dependency of the package.
    np: Any,
    queries: Any,
    query_docs: Any,
    pool: Any,
    pool_docs: Any,
    keep: list[int] | None = None,
) -> tuple[list[int], list[float]]:
    """Gold rank and margin per query for one (queries, pool) pair.

    `keep` is the rows to score. Arms that are compared with each other must be
    given the same rows (`shared_pool`): the default, each arm's own non-refused
    rows, is right only for an arm compared with nothing of the same chunking.
    """
    if keep is None:
        keep = [i for i, v in enumerate(pool) if v is not None]
    if not keep:
        # No row that every compared arm embedded: nothing is retrievable, which
        # is the honest answer. An empty matrix used to raise
        # numpy.AxisError out of the comparison (2026-11-18 review), and
        # `shared_pool` returns [] legitimately when one arm refused every row.
        return [UNRANKED] * len(queries), [-math.inf] * len(queries)
    matrix = np.array([pool[i] for i in keep], dtype=np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    documents = [pool_docs[i] for i in keep]
    ranks, margins = [], []
    for vector, gold in zip(queries, query_docs, strict=True):
        if vector is None:
            ranks.append(UNRANKED)
            margins.append(-math.inf)
            continue
        q = np.asarray(vector, dtype=np.float32)
        similarities = (matrix @ (q / np.linalg.norm(q))).tolist()
        rank, margin = gold_rank_and_margin(similarities, documents, gold)
        ranks.append(rank)
        margins.append(margin)
    return ranks, margins


def command_compare_models(args: argparse.Namespace) -> int:
    try:
        import numpy as np
    except ImportError:
        print("compare-models needs numpy in the environment running it", file=sys.stderr)
        return 1
    names = args.models.split(",")
    if BASELINE_MODEL not in names:
        print(f"--models must include {BASELINE_MODEL}, the control's query side", file=sys.stderr)
        return 1
    out_dir = Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    config = guarded_config()
    sample_path = out_dir / "sample.json"
    if not sample_path.exists():
        with get_engine(config.database.url).connect() as conn:
            sample = compare_sample(conn, args.collection, args.documents, random.Random(SEED))
        sample_path.write_text(json.dumps(sample))
    sample = json.loads(sample_path.read_text())
    papers = sample["papers"]
    digest = hashlib.sha256(sample_path.read_bytes()).hexdigest()[:12]
    print(
        f"sample {digest}: {len(papers)} papers, {sample['misaligned']} misaligned skipped",
        flush=True,
    )

    for name in names:
        run_model(config, MODELS[name], sample, out_dir, args.port)

    short_docs = [p["id"] for p in papers for _ in p["short"]]
    long_docs = [p["id"] for p in papers for _ in p["long"]]
    stored = [v for p in papers for v in p["stored"]]
    loaded = {name: json.loads((out_dir / f"{name}.json").read_text()) for name in names}
    # Every arm of a granularity is scored on the rows all of them embedded. A
    # refusal used to delete a chunk from the fresh arm's pool only, and the
    # chunks the server refuses are dot-leader tables of contents that sit in
    # the stored index as hubs outranking the gold document: 21 refusals made
    # fresh v2-moe "beat" stored on 99 phrase queries it merely never saw them on.
    short_keep = shared_pool([stored] + [r["short"] for r in loaded.values()])
    long_keep = shared_pool([r["long"] for r in loaded.values() if "long" in r])
    lines = [
        f"\nscored on shared pools: {len(short_keep)}/{len(short_docs)} chunks at 320, "
        f"{len(long_keep)}/{len(long_docs)} at 1300"
    ]
    for kind in ("title", "phrase"):
        query_docs = [p["id"] for p in papers if p[kind]]
        # The control pairs fresh v2-moe queries with the stored index vectors,
        # which is what production search does.
        arms = {
            "v2-moe stored@320": score_arm(
                np, loaded[BASELINE_MODEL][f"q_{kind}"], query_docs, stored, short_docs, short_keep
            )
        }
        for name, result in loaded.items():
            arms[f"{name}@320"] = score_arm(
                np, result[f"q_{kind}"], query_docs, result["short"], short_docs, short_keep
            )
            if "long" in result:
                arms[f"{name}@1300"] = score_arm(
                    np, result[f"q_{kind}"], query_docs, result["long"], long_docs, long_keep
                )
        baseline = arms["v2-moe stored@320"][0]
        lines.append(f"\n{kind} -> body  (n={len(query_docs)}, pool {len(papers)} papers)")
        lines.append(
            f"  {'arm':<22} {'recall@1':>9} {'recall@10':>10} {'MRR':>7} {'margin':>8}"
            f" {'better':>7} {'worse':>6} {'sign p':>9}"
        )
        for arm, (ranks, margins) in arms.items():
            m = summarise(ranks, margins)
            better, worse, p = paired(ranks, baseline)
            lines.append(
                f"  {arm:<22} {m['recall@1']:>9.3f} {m['recall@10']:>10.3f} "
                f"{m['MRR']:>7.3f} {m['margin']:>8.4f} {better:>7} {worse:>6} {p:>9.2g}"
            )
    lines.append("\nthroughput through llama-server (same machine, sequential runs)")
    for name, result in loaded.items():
        for granularity in ("short", "long"):
            if f"{granularity}_tokens" in result:
                tokens = result[f"{granularity}_tokens"]
                seconds = result[f"{granularity}_seconds"]
                refused = sum(v is None for v in result[granularity])
                lines.append(
                    f"  {name:<14} {granularity:<6} {tokens:>9} tokens {seconds:>7.0f}s "
                    f"{tokens / seconds:>6.0f} tok/s  {refused} refused"
                )
    print("\n".join(lines))
    return 0


def active_revision(conn: Connection, collection: str) -> Any:
    """The collection's active pipeline revision row."""
    return conn.execute(
        text(
            "select extractor_profile_id, chunk_profile_id, embedding_profile_id "
            "from pipeline_revisions where collection = :c and status = 'active'"
        ),
        {"c": collection},
    ).one()


#: Rows the trigram probe scans to extrapolate a full-corpus scan from.
TRIGRAM_PROBE_ROWS = 20_000


def fuzzy_scope(table: str) -> str:
    """The join and filters that keep a lexical candidate inside the searched rows.

    The same scope as `lexical_sql`: the per-profile vector table's own columns.
    """
    return (
        f"JOIN {table} ev ON ev.chunk_id = c.id "
        "JOIN source_documents sd ON sd.id = c.document_id "
        "WHERE ev.collection = :collection "
        "AND ev.chunk_profile_id = :chunk_profile_id "
        "AND ev.extractor_profile_id = :extractor_profile_id "
    )


def trigram_arms(
    conn: Connection, table: str, scope: dict[str, Any], query: str
) -> tuple[list[str], list[str]]:
    """(similarity arm, word_similarity arm) over every chunk, as document keys.

    A sequential scan: no index backs these functions here. `word_similarity`
    is the one that fits a short query against a long chunk; plain `similarity`
    divides by the chunk's whole trigram set and so cannot reach its threshold
    for a 25-character phrase against a 1,500-character chunk. Both are here
    because the plan named `similarity`.
    """
    rows = conn.execute(
        text(
            "SELECT sd.source_path AS source_path, c.s AS s, c.w AS w FROM ("
            # OFFSET 0 keeps the planner from inlining the two scores into the
            # filter, which would compute each twice per row of a 2.4M-row scan.
            "  SELECT id, document_id, similarity(content, :q) AS s, "
            "         word_similarity(:q, content) AS w FROM chunks_v2 OFFSET 0"
            ") c " + fuzzy_scope(table) +
            "AND (c.s >= :ts OR c.w >= :tw) ORDER BY c.w DESC LIMIT 300"
        ),
        {"q": query, "ts": TRIGRAM_SIMILARITY, "tw": TRIGRAM_WORD_SIMILARITY, **scope},
    ).fetchall()
    by_similarity = sorted((r for r in rows if r.s >= TRIGRAM_SIMILARITY), key=lambda r: -r.s)
    by_word = [r for r in rows if r.w >= TRIGRAM_WORD_SIMILARITY]
    return (
        deduplicate([document_key(r.source_path) for r in by_similarity]),
        deduplicate([document_key(r.source_path) for r in by_word]),
    )


def relaxed_arm(
    conn: Connection, table: str, scope: dict[str, Any], query: str, limit: int
) -> list[str]:
    """Document keys of chunks holding >= RELAXED_TERM_SHARE of the query's terms."""
    config = LEXICAL_TEXT_CONFIG
    lexemes = [
        r[0]
        for r in conn.execute(
            text(f"SELECT lexeme FROM unnest(to_tsvector('{config}', :q))"), {"q": query}
        )
    ]
    tsquery = relaxed_tsquery(lexemes, RELAXED_TERM_SHARE)
    if tsquery is None:
        return []
    rows = conn.execute(
        text(
            "SELECT sd.source_path AS source_path FROM ("
            "  SELECT id, document_id, content FROM chunks_v2 "
            f"  WHERE to_tsvector('{config}', content) @@ CAST(:tsq AS tsquery) LIMIT :pool"
            ") c " + fuzzy_scope(table) +
            f"ORDER BY ts_rank(to_tsvector('{config}', c.content), "
            "CAST(:orq AS tsquery)) DESC LIMIT :k"
        ),
        {
            "tsq": tsquery,
            "orq": " | ".join(quote_lexeme(t) for t in lexemes),
            "pool": get_config().search.lexical_candidate_pool,
            "k": limit,
            **scope,
        },
    ).fetchall()
    return deduplicate([document_key(r.source_path) for r in rows])


def command_fuzzy(args: argparse.Namespace) -> int:
    payload = json.loads(Path(args.queries).expanduser().read_text())
    kinds = args.kinds.split(",")
    queries = [Query(**q) for q in payload["queries"] if q["kind"] in kinds]
    collection = payload["collection"]
    refused = refuse_trigram(args)
    if refused is not None:
        return refused
    config = guarded_config()
    engine = get_engine(config.database.url)

    with engine.connect() as conn:
        revision = active_revision(conn, collection)
        table = vector_table_name(int(revision.embedding_profile_id))
        scope = {
            "collection": collection,
            "chunk_profile_id": revision.chunk_profile_id,
            "extractor_profile_id": revision.extractor_profile_id,
        }
        if not args.no_trigram:
            chunks = conn.execute(
                text("SELECT reltuples::bigint FROM pg_class WHERE relname = 'chunks_v2'")
            ).scalar_one()
            typo = next((q.query for q in queries if q.kind == "phrase-typo"), queries[0].query)
            began = time.perf_counter()
            conn.execute(
                text(
                    "SELECT max(word_similarity(:q, content)), max(similarity(content, :q)) "
                    "FROM (SELECT content FROM chunks_v2 LIMIT :n) t"
                ),
                {"q": typo, "n": TRIGRAM_PROBE_ROWS},
            )
            probe = time.perf_counter() - began
            per_query = probe / TRIGRAM_PROBE_ROWS * chunks
            print(
                f"trigram scan: {probe:.2f}s for {TRIGRAM_PROBE_ROWS} of ~{chunks:,} chunks; "
                f"about {per_query:.0f}s per query on one core (parallel workers divide it), "
                f"~{per_query * sum(q.kind == 'phrase-typo' for q in queries) / 60:.0f} min "
                "for the typo'd set",
                flush=True,
            )
        if args.estimate_only:
            return 0  # with --no-trigram there is nothing to estimate
        # Unscanned, the trigram arms would score as "never fired", not as absent.
        variants = (
            tuple(v for v in FUZZY_VARIANTS if not v.startswith("trigram"))
            if args.no_trigram
            else FUZZY_VARIANTS
        )

        searcher = Searcher(config)
        arm_limit = arm_fetch_limit(PRODUCTION_DEPTH)
        records: list[FuzzyRecord] = []
        began = time.perf_counter()
        for i, query in enumerate(queries, start=1):
            vector, lexical = split_arms(
                searcher.candidates(query.query, top_k=PRODUCTION_DEPTH, collections=[collection])
            )
            lexical_docs = [document_key(r["source_path"]) for r in lexical]
            similarity: list[str] = []
            word: list[str] = []
            if not lexical_docs and not args.no_trigram:
                similarity, word = trigram_arms(conn, table, scope, query.query)
            records.append(
                FuzzyRecord(
                    query=query.query,
                    gold=query.gold,
                    kind=query.kind,
                    vector=[document_key(r["source_path"]) for r in vector],
                    lexical=lexical_docs,
                    shipped_lead=(
                        "lexical"
                        if searcher.lexical_should_lead(query.query, [collection])
                        else "vector"
                    ),
                    similarity=similarity,
                    word_similarity=word,
                    relaxed=relaxed_arm(conn, table, scope, query.query, arm_limit),
                )
            )
            if i % 20 == 0:
                print(f"  {i}/{len(queries)} ({time.perf_counter() - began:.0f}s)", flush=True)

    out = Path(args.out).expanduser()
    out.write_text(json.dumps([asdict(r) for r in records]))
    counts = {k: sum(r.kind == k for r in records) for k in kinds}
    fired = sum(not r.lexical for r in records)
    print(f"{fired}/{len(records)} queries had an empty lexical arm; records in {out}")
    report = fuzzy_report(records, PRODUCTION_DEPTH, variants)
    print(format_fuzzy(report, counts, PRODUCTION_DEPTH))
    return 0


def command_riders(args: argparse.Namespace) -> int:
    """Score the three chunking riders against fresh v2-moe, per document."""
    try:
        import numpy as np
    except ImportError:
        print("riders needs numpy in the environment running it", file=sys.stderr)
        return 1
    out_dir = Path(args.out).expanduser()
    control_path = out_dir / f"{BASELINE_MODEL}.json"
    if not (out_dir / "sample.json").exists() or not control_path.exists():
        print(f"riders needs sample.json and {control_path.name} (compare-models)", file=sys.stderr)
        return 1
    papers = json.loads((out_dir / "sample.json").read_text())["papers"]
    control = json.loads(control_path.read_text())

    spans = [reconstruct_span(p["long"]) for p in papers]
    texts = [rider_chunks(span, STORED_CHUNK_SIZE, STORED_CHUNK_OVERLAP) for span in spans]
    counts = [len(t) for t in texts]
    flat = [c for t in texts for c in t]
    short = [c for p in papers for c in p["short"]]
    encoding = tokenizer()

    def tiktoken_of(chunks: list[str]) -> int:
        return sum(len(encoding.encode(c, disallowed_special=())) for c in chunks)

    print(f"{len(papers)} papers, rider census over their spans:")
    for name, value in rider_census(spans).items():
        print(f"  {name:<28} {value:>7}")
    dropped = sum(is_punctuation_dominated(c) for c in short)
    print(
        f"  control chunks {len(short)}, riders chunks {len(flat)}, "
        f"punctuation-dominated control chunks {dropped}"
    )
    # Model tokens per tiktoken token, from the control run, projects the rider
    # arm's cost at the control's throughput.
    ratio = control["short_tokens"] / tiktoken_of(short)
    projected = tiktoken_of(flat) * ratio
    rate = control["short_tokens"] / control["short_seconds"]
    print(
        f"  embedding {projected:,.0f} model tokens at the control's {rate:.0f} tok/s "
        f"= about {projected / rate / 60:.0f} min"
    )
    if args.dry_run:
        return 0

    cache = out_dir / f"{RIDERS_ARM}.json"
    if cache.exists():
        print(f"  {RIDERS_ARM}: cached", flush=True)
    else:
        spec = MODELS[BASELINE_MODEL]
        with serving(get_config(), spec, out_dir, args.port) as url:
            vectors, tokens, seconds = embed_all(
                url, [format_for(spec, c, query=False) for c in flat], RIDERS_ARM
            )
        refused = sum(v is None for v in vectors)
        print(
            f"  {RIDERS_ARM}: {len(flat)} chunks, {tokens} tokens in {seconds:.0f}s "
            f"({tokens / seconds:.0f} tok/s), {refused} refused",
            flush=True,
        )
        cache.write_text(
            json.dumps(
                {"model": RIDERS_ARM, "counts": counts, "chunks": vectors,
                 "tokens": tokens, "seconds": seconds}
            )
        )
    riders = json.loads(cache.read_text())
    if riders["counts"] != counts:
        print(f"{cache} was built by different riders; delete it", file=sys.stderr)
        return 1

    docs = [p["id"] for p in papers for _ in p["short"]]
    rider_docs = [p["id"] for p, n in zip(papers, counts, strict=True) for _ in range(n)]
    stored = [v for p in papers for v in p["stored"]]
    keep = shared_pool([stored, control["short"]])
    # The control without the chunks 2b would drop, so 2c and 2e are visible
    # apart from the hubs the server's refusals already removed from it.
    keep_clean = [i for i in keep if not is_punctuation_dominated(short[i])]
    results: dict[str, dict[str, tuple[list[int], list[float]]]] = {}
    for kind in ("title", "phrase"):
        query_docs = [p["id"] for p in papers if p[kind]]
        queries = control[f"q_{kind}"]
        results[kind] = {
            "stored@320": score_arm(np, queries, query_docs, stored, docs, keep),
            "control: fresh v2-moe@320": score_arm(
                np, queries, query_docs, control["short"], docs, keep
            ),
            "control without 2b chunks": score_arm(
                np, queries, query_docs, control["short"], docs, keep_clean
            ),
            "riders (2b+2c+2e)": score_arm(np, queries, query_docs, riders["chunks"], rider_docs),
        }
    outcome = {}
    for kind, arms in results.items():
        baseline = arms["control: fresh v2-moe@320"][0]
        print(f"\n{kind} -> body  (n={len(arms['stored@320'][0])}, pool {len(papers)} papers)")
        print(
            f"  {'arm':<28} {'recall@1':>9} {'recall@10':>10} {'MRR':>7}"
            f" {'better':>7} {'worse':>6} {'sign p':>9}"
        )
        for arm, (ranks, margins) in arms.items():
            m = summarise(ranks, margins)
            better, worse, p = paired(ranks, baseline)
            print(
                f"  {arm:<28} {m['recall@1']:>9.3f} {m['recall@10']:>10.3f} {m['MRR']:>7.3f}"
                f" {better:>7} {worse:>6} {p:>9.2g}"
            )
            if arm.startswith("riders"):
                outcome[kind] = paired_at_1(ranks, baseline)
    passed = rider_verdict(outcome["title"], outcome["phrase"])
    for kind, (better, worse, p) in outcome.items():
        print(f"riders vs control, {kind} recall@1: better {better}, worse {worse}, p {p:.2g}")
    print(f"\nrider rule (recall@1 vs the control row; p < {RIDER_P} on one kind, "
          f"no loss on the other): {'PASS' if passed else 'FAIL'}")
    return 0


# --------------------------------------------------------------------------
# Wave A diagnostics: read-only guard, lexical-arm variants, ties, explain, pairing
# --------------------------------------------------------------------------
#
# Functions marked (pure) take and return values; the `command_*` functions and the
# two rank-file readers/writers are the shells.

#: Session option that makes Postgres refuse every write on a connection. Applied
#: through the URL, so it covers each connection of the engine `Searcher` takes
#: from `get_engine` as well as the ones the script opens itself. A session can
#: still `SET` it back; this stops accidents, not a script that tries.
READ_ONLY_OPTION = "-c default_transaction_read_only=on"

#: Pre-registered adoption rule for a ranking variant (A5, C7, D10), decided
#: by the user 2026-11-30 (PLAN.md decision log): a query is better or worse
#: when its gold rank moves at all within the top `RULE_CUTOFF`; the variant is
#: adopted when, pooled over every query set, better > worse at p < `ADOPT_P`,
#: and no single set has worse > better at p < `LOSS_P`.
ADOPT_P = 0.01
LOSS_P = 0.05
RULE_CUTOFF = 10


def clip_rank(rank: int, cutoff: int = RULE_CUTOFF) -> int:
    """A rank past `cutoff` (or `UNRANKED`) as ``cutoff + 1`` (pure).

    So 30 -> 20 is no movement under the rule, while 11 -> 9 is.
    """
    return rank if rank <= cutoff else cutoff + 1


def adoption_verdict(per_set: dict[str, tuple[int, int]]) -> dict[str, Any]:
    """The pre-registered rule over per-set (better, worse) counts (pure)."""
    better = sum(b for b, _ in per_set.values())
    worse = sum(w for _, w in per_set.values())
    p = sign_test(better, worse)
    losing = [s for s, (b, w) in per_set.items() if w > b and sign_test(b, w) < LOSS_P]
    return {
        "better": better,
        "worse": worse,
        "p": p,
        "losing_sets": losing,
        "passed": better > worse and p < ADOPT_P and not losing,
    }


def format_verdict(verdict: dict[str, Any]) -> str:
    """One line stating the rule's reading (pure)."""
    losing = ", ".join(verdict["losing_sets"]) or "none"
    return (
        f"rule: {'PASS' if verdict['passed'] else 'FAIL'} -- pooled top-{RULE_CUTOFF} "
        f"better {verdict['better']} / worse {verdict['worse']}, p {verdict['p']:.2g} "
        f"(needs better > worse at p < {ADOPT_P}); sets worse at p < {LOSS_P}: {losing}"
    )


def a5_verdict(rows: dict[str, dict[str, tuple[str, Paired, Paired]]]) -> dict[str, Any]:
    """A5's reading: `shipped_lead_tiebreak` vs `shipped`, any-rank, every set (pure).

    `ablate` ranks to its depth, and a gold past it is `UNRANKED` on both
    sides, so at depth `RULE_CUTOFF` any-rank movement is the rule's metric.
    """
    return adoption_verdict(
        {kind: policies["shipped_lead_tiebreak"][2][:2] for kind, policies in rows.items()}
    )

#: The JSON spelling of `UNRANKED` in a per-query ranks file.
UNRANKED_LABEL = "UNRANKED"

LEXICAL_VARIANTS = ("shipped", "scoped-lexical", "lexical-tiebreak")


def read_only_url(url: URL) -> URL:
    """`url` with the read-only session option added to any it already has (pure)."""
    existing = url.query.get("options")
    if existing is None:
        options = READ_ONLY_OPTION
    else:
        current = existing if isinstance(existing, str) else " ".join(existing)
        options = current if READ_ONLY_OPTION in current else f"{current} {READ_ONLY_OPTION}"
    return url.update_query_dict({"options": options})


def guarded_config(config: Config | None = None) -> Config:
    """The config with its database URL made read-only (mutates and returns it).

    Every engine is built from `config.database.url`, `Searcher` included, so
    patching the one URL guards every live connection this script opens.
    """
    config = config or get_config()
    guarded = read_only_url(config.database.url)
    config.database.url_override = SecretStr(guarded.render_as_string(hide_password=False))
    return config


def refuse_trigram(args: argparse.Namespace) -> int | None:
    """Exit code if `fuzzy` was asked for the trigram arms, else None (pure).

    They need `CREATE EXTENSION pg_trgm`, a write, and a trigram index needs the
    user's own approval (PLAN.md decision log, 2026-11-26).
    """
    if args.no_trigram:
        return None
    print(
        "fuzzy: refusing the trigram arms. Every connection this script opens is "
        "read-only (default_transaction_read_only), so CREATE EXTENSION pg_trgm "
        "cannot run, and a trigram index needs the user's approval. "
        "Re-run with --no-trigram to score the relaxed OR arm alone.",
        file=sys.stderr,
    )
    return 1


def _match_and_rank(text_config: str, relaxed: bool) -> tuple[str, str]:
    """The match and rank expressions `vector_store.lexical_sql` builds (pure)."""
    if relaxed:
        return "CAST(:tsq AS tsquery)", "CAST(:orq AS tsquery)"
    expression = f"plainto_tsquery('{text_config}', :query)"
    return expression, expression


def scoped_lexical_sql(profile_id: int, *, text_config: str, relaxed: bool = False) -> str:
    """C7's variant: the scope filter applies before the pool LIMIT (pure).

    The shipped query takes the first `:pool` text matches of the whole,
    multi-collection `chunks_v2` and filters scope afterwards, so other
    collections and superseded revisions can fill the pool. Here the vector row
    that defines scope is joined inside the pool, which makes the pool count only
    in-scope matches. Whether the planner still reaches the GIN index is the
    question `explain` answers; the shipped docstring says it may not.
    """
    table = vector_table_name(profile_id)
    match, ranked = _match_and_rank(text_config, relaxed)
    rank = f"ts_rank(to_tsvector('{text_config}', c.content), {ranked})"
    return (
        "SELECT sd.id AS document_id, sd.collection AS collection, "
        f"sd.source_path AS source_path, c.content AS content, {rank} AS rank "
        "FROM ("
        "  SELECT c0.id, c0.document_id, c0.content FROM chunks_v2 c0 "
        f"  JOIN {table} ev0 ON ev0.chunk_id = c0.id "
        f"  WHERE to_tsvector('{text_config}', c0.content) @@ {match} "
        "  AND ev0.collection = :collection "
        "  AND ev0.chunk_profile_id = :chunk_profile_id "
        "  AND ev0.extractor_profile_id = :extractor_profile_id "
        "  LIMIT :pool"
        ") c "
        "JOIN source_documents sd ON sd.id = c.document_id "
        f"ORDER BY {rank} DESC "
        "LIMIT :k"
    )


def tiebreak_lexical_sql(profile_id: int, *, text_config: str, relaxed: bool = False) -> str:
    """D10's variant: the shipped query plus (document id, chunk index) as a tie key (pure)."""
    sql: str = lexical_sql(profile_id, text_config=text_config, relaxed=relaxed)
    inner = "SELECT id, document_id, content FROM chunks_v2"
    tail = " DESC LIMIT :k"
    if sql.count(inner) != 1 or not sql.endswith(tail):
        raise RuntimeError("lexical_sql changed shape: update tiebreak_lexical_sql")
    sql = sql.replace(inner, "SELECT id, document_id, chunk_index, content FROM chunks_v2")
    return sql[: -len(tail)] + " DESC, c.document_id, c.chunk_index LIMIT :k"


def lexical_sql_for(variant: str) -> Callable[..., str]:
    """The lexical-arm SQL builder for a variant name (pure)."""
    builders: dict[str, Callable[..., str]] = {
        "shipped": lexical_sql,
        "scoped-lexical": scoped_lexical_sql,
        "lexical-tiebreak": tiebreak_lexical_sql,
    }
    if variant not in builders:
        raise ValueError(f"unknown lexical variant {variant!r}; choose from {LEXICAL_VARIANTS}")
    return builders[variant]


@contextlib.contextmanager
def swapped_lexical_sql(variant: str) -> Iterator[None]:
    """Run `Searcher` with a variant's lexical SQL, then put the shipped one back.

    `Searcher` resolves `lexical_sql` from `cementic.search` at call time, so
    rebinding that name swaps the arm without editing `src/`. The shipped variant
    rebinds nothing: it is the production path itself.
    """
    # getattr/setattr: `lexical_sql` is imported into `cementic.search`, not
    # re-exported, so mypy's strict re-export check refuses the attribute form.
    builder = lexical_sql_for(variant)
    original = getattr(search_module, "lexical_sql")  # noqa: B009
    if builder is original:
        yield
        return
    setattr(search_module, "lexical_sql", builder)  # noqa: B010
    try:
        yield
    finally:
        setattr(search_module, "lexical_sql", original)  # noqa: B010


def encode_rank(rank: float) -> int | str:
    """A gold rank as stored in a ranks file: an int, or `UNRANKED` (pure)."""
    return UNRANKED_LABEL if rank >= UNRANKED else int(rank)


def decode_rank(value: object) -> int:
    """Inverse of `encode_rank`; refuses any other spelling of absence (pure)."""
    if value == UNRANKED_LABEL:
        return UNRANKED
    if isinstance(value, int) and not isinstance(value, bool) and 1 <= value < UNRANKED:
        return value
    raise ValueError(f"not a rank: {value!r} (a position from 1, or {UNRANKED_LABEL!r})")


def rank_records(queries: list[Query], ranks: list[float]) -> list[dict[str, Any]]:
    """Per-query gold ranks for a ranks file; the id is the query's file position (pure)."""
    if len(queries) != len(ranks):
        raise ValueError(f"{len(queries)} queries but {len(ranks)} ranks")
    return [
        {"id": i, "query": q.query, "kind": q.kind, "rank": encode_rank(r)}
        for i, (q, r) in enumerate(zip(queries, ranks, strict=True))
    ]


def inside_repo(path: Path) -> bool:
    """Whether `path` is under this repository (pure). Rank files hold query text."""
    root = Path(__file__).resolve().parents[1]
    return root in path.expanduser().resolve().parents


def write_rank_file(
    path: Path,
    *,
    variant: str,
    queries: str,
    depth: int,
    records: list[dict[str, Any]],
    lexical_pool: int | None = None,
) -> None:
    """Write per-query ranks as JSON, creating the directory (shell)."""
    payload = {
        "variant": variant,
        "queries": queries,
        "depth": depth,
        "lexical_pool": lexical_pool,
        "ranks": records,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1))


#: What two ranks files must share to be paired; only the variant may differ.
#: A depth mismatch turns gold ranks past the smaller depth into UNRANKED on
#: one side only, which reads as wins and losses that no ranking caused.
COMPARABLE_SETTINGS = ("depth", "lexical_pool")


def load_rank_settings(path: Path) -> dict[str, Any]:
    """The settings a ranks file was scored under (shell)."""
    payload = json.loads(path.read_text())
    return {key: payload.get(key) for key in ("variant", "queries", "depth", "lexical_pool")}


def pooling_overlap(files: list[frozenset[tuple[str, ...]]]) -> int:
    """Refuse a query set pooled twice; count queries shared across files (pure).

    Each entry is one pooled file's queries. Compared by content, since the
    recorded path is as typed (`c.q` and `./c.q` are one file). Two identical
    sets raise; a partial overlap -- the control and A3 title sets can share a
    title -- is legitimate and returned, so the reader can weigh it.
    """
    for i, current in enumerate(files):
        for j in range(i):
            if current == files[j]:
                raise ValueError(
                    f"pooled files {j + 1} and {i + 1} hold the same queries: one query "
                    "file pooled twice, which would count its queries twice"
                )
    seen: dict[tuple[str, ...], int] = {}
    for current in files:
        for query in current:
            seen[query] = seen.get(query, 0) + 1
    return sum(1 for count in seen.values() if count > 1)


def format_overlap(shared: int, files: list[frozenset[tuple[str, ...]]]) -> str:
    """The shared-queries note with each file's shared share, or "" (pure).

    The share separates one shared title from a near-copy of a file.
    """
    if not shared:
        return ""
    counts: dict[tuple[str, ...], int] = {}
    for current in files:
        for query in current:
            counts[query] = counts.get(query, 0) + 1
    shares = ", ".join(
        f"{round(100 * sum(counts[q] > 1 for q in f) / len(f))}% of file {i}"
        for i, f in enumerate(files, start=1)
        if f
    )
    return (
        f"note: {shared} queries appear in more than one pooled file ({shares}); each "
        "counts once per file in the pooled verdict"
    )


def check_comparable(baseline: dict[str, Any], variant: dict[str, Any]) -> None:
    """Refuse to pair ranks scored under different settings (pure).

    A file with no recorded pool predates the field, so nothing says the two
    pools agree: refused too, rather than assumed equal.
    """
    depth = baseline.get("depth")
    if isinstance(depth, int) and depth < RULE_CUTOFF:
        raise ValueError(
            f"the ranks were scored at depth {depth}, below the rule's top-{RULE_CUTOFF}: "
            f"a gold at ranks {depth + 1}-{RULE_CUTOFF} reads as UNRANKED; re-score deeper"
        )
    for key in COMPARABLE_SETTINGS:
        if baseline.get(key) is None or baseline.get(key) != variant.get(key):
            raise ValueError(
                f"the ranks files differ in {key} ({baseline.get(key)!r} vs "
                f"{variant.get(key)!r}); re-score one so only the variant differs"
            )


def load_rank_file(path: Path) -> list[dict[str, Any]]:
    """Read a ranks file, validating every rank (shell)."""
    records: list[dict[str, Any]] = json.loads(path.read_text())["ranks"]
    for record in records:
        decode_rank(record["rank"])
    return records


def pair_ranks(
    baseline: list[dict[str, Any]], variant: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Per kind, the variant against the baseline, as the rules pair them (pure).

    `better`/`worse` count any rank movement (`paired`); the `_at_1` counts are
    recall@1 alone (`paired_at_1`). Pairing is by query id, and the two files
    must hold the same queries.
    """
    base = {r["id"]: r for r in baseline}
    var = {r["id"]: r for r in variant}
    same = base.keys() == var.keys() and all(
        (base[i]["query"], base[i]["kind"]) == (var[i]["query"], var[i]["kind"]) for i in base
    )
    if not same:
        raise ValueError("the two ranks files are not over the same queries")
    kinds: dict[str, list[int]] = {}
    for record in baseline:
        kinds.setdefault(record["kind"], []).append(record["id"])
    result: dict[str, dict[str, Any]] = {}
    for kind, ids in kinds.items():
        b = [decode_rank(base[i]["rank"]) for i in ids]
        v = [decode_rank(var[i]["rank"]) for i in ids]
        better, worse, p = paired(v, b)
        better1, worse1, p1 = paired_at_1(v, b)
        better10, worse10, p10 = paired([clip_rank(r) for r in v], [clip_rank(r) for r in b])
        result[kind] = {
            "n": len(ids),
            "better": better,
            "worse": worse,
            "p": p,
            "better_at_1": better1,
            "worse_at_1": worse1,
            "p_at_1": p1,
            "better_top10": better10,
            "worse_top10": worse10,
            "p_top10": p10,
        }
    return result


def format_pairing(pairing: dict[str, dict[str, Any]]) -> str:
    """The per-kind paired table and the rule's verdict (pure).

    The `top-10` columns are the rule's metric; any-rank and recall@1 are shown
    for reading, and `*` marks p < `ADOPT_P` on any column.
    """
    lines = [
        "variant vs baseline, two-sided sign test per kind",
        f"{'kind':<22} {'n':>5} {'b top-10':>9} {'w':>4} {'p':>8} "
        f"{'b any':>6} {'w':>4} {'p':>8} {'b@1':>5} {'w@1':>5} {'p@1':>8}",
    ]

    def star(p: float) -> str:
        return "*" if p < ADOPT_P else " "

    for kind, r in pairing.items():
        lines.append(
            f"{kind:<22} {r['n']:>5} {r['better_top10']:>9} {r['worse_top10']:>4} "
            f"{r['p_top10']:>8.4f}{star(r['p_top10'])}"
            f"{r['better']:>6} {r['worse']:>4} {r['p']:>8.4f}{star(r['p'])}"
            f"{r['better_at_1']:>5} {r['worse_at_1']:>5} {r['p_at_1']:>8.4f}{star(r['p_at_1'])}"
        )
    verdict = adoption_verdict(
        {kind: (r["better_top10"], r["worse_top10"]) for kind, r in pairing.items()}
    )
    lines.append(format_verdict(verdict))
    return "\n".join(lines)


def sample_per_kind(queries: list[Query], n: int | None, seed: int) -> list[Query]:
    """At most `n` queries of each kind, seeded, in file order; None keeps all (pure)."""
    if n is None:
        return list(queries)
    by_kind: dict[str, list[int]] = {}
    for i, q in enumerate(queries):
        by_kind.setdefault(q.kind, []).append(i)
    rng = random.Random(seed)
    keep: set[int] = set()
    for indices in by_kind.values():
        keep.update(rng.sample(indices, min(n, len(indices))))
    return [q for i, q in enumerate(queries) if i in keep]


def tie_stats(ranks: list[float], k: int) -> dict[str, Any]:
    """How one query's lexical matches tie on `ts_rank` (pure).

    `matches` vs `distinct` is D10's `count(*)` vs `count(DISTINCT rank)`.
    `top_group` is the size of the best-ranked group of equal ranks, and
    `cut_in_tie` says whether the arm's cut at `k` rows falls inside a tie, so
    that which tied chunk survives the cut is arbitrary.
    """
    ordered = sorted(ranks, reverse=True)
    return {
        "matches": len(ordered),
        "distinct": len(set(ordered)),
        "top_group": ordered.count(ordered[0]) if ordered else 0,
        "cut_in_tie": len(ordered) > k and ordered[k - 1] == ordered[k],
    }


def summarise_ties(stats: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """Per kind: pooled distinct/matches and the share of queries that tie (pure)."""
    out: dict[str, dict[str, Any]] = {}
    for kind, group in stats.items():
        hit = [s for s in group if s["matches"] > 0]
        matches = sum(s["matches"] for s in hit)
        distinct = sum(s["distinct"] for s in hit)
        ratios = sorted(s["distinct"] / s["matches"] for s in hit)
        out[kind] = {
            "queries": len(group),
            "with_matches": len(hit),
            "matches": matches,
            "distinct": distinct,
            "distinct_over_matches": distinct / matches if matches else None,
            "median_query_ratio": ratios[len(ratios) // 2] if ratios else None,
            "min_query_ratio": ratios[0] if ratios else None,
            "share_with_ties": (
                sum(s["distinct"] < s["matches"] for s in hit) / len(hit) if hit else None
            ),
            "share_top_tied": (
                sum(s["top_group"] > 1 for s in hit) / len(hit) if hit else None
            ),
            "share_cut_in_tie": (
                sum(s["cut_in_tie"] for s in hit) / len(hit) if hit else None
            ),
        }
    return out


def format_ties(summary: dict[str, dict[str, Any]]) -> str:
    """Per-kind tie table (pure). A ratio well below 1 confirms D10's ties."""

    def cell(value: float | None) -> str:
        return f"{value:>8.3f}" if value is not None else f"{'-':>8}"

    lines = [
        "ts_rank ties among each query's lexical matches (distinct/matches; 1.0 = no ties)",
        f"{'kind':<22} {'queries':>7} {'matched':>7} {'pooled':>8} {'median':>8} {'min':>8}"
        f" {'w/ties':>8} {'top tied':>8} {'cut tied':>8}",
    ]
    for kind, s in summary.items():
        lines.append(
            f"{kind:<22} {s['queries']:>7} {s['with_matches']:>7}"
            f"{cell(s['distinct_over_matches'])}{cell(s['median_query_ratio'])}"
            f"{cell(s['min_query_ratio'])}{cell(s['share_with_ties'])}"
            f"{cell(s['share_top_tied'])}{cell(s['share_cut_in_tie'])}"
        )
    return "\n".join(lines)


def explain_statement(sql: str) -> str:
    """`sql` under EXPLAIN (ANALYZE, BUFFERS) (pure)."""
    return f"EXPLAIN (ANALYZE, BUFFERS) {sql}"


def plan_facts(lines: list[str], index_name: str) -> dict[str, Any]:
    """What C7 needs from a plan: GIN access, a chunk seq scan, time, buffers (pure)."""
    time_ms = None
    for line in lines:
        found = re.search(r"Execution Time: ([\d.]+) ms", line)
        if found:
            time_ms = float(found.group(1))
    hit = read = None
    for line in lines:
        found = re.search(r"Buffers: shared (.*)", line)
        if found:
            fields = dict(re.findall(r"(hit|read)=(\d+)", found.group(1)))
            hit, read = int(fields.get("hit", 0)), int(fields.get("read", 0))
            break  # the top node's line covers its whole subtree
    seq_scans = sorted(
        {found.group(1) for line in lines if (found := re.search(r"Seq Scan on (\w+)", line))}
    )
    return {
        "uses_gin": any("Index Scan" in line and index_name in line for line in lines),
        "seq_scan_on_chunks": "chunks_v2" in seq_scans,
        # Any relation, not just chunks_v2: a scoped plan can keep GIN on the
        # chunks while the scope join walks the per-profile vector table.
        "seq_scans": seq_scans,
        "execution_ms": time_ms,
        "shared_hit": hit,
        "shared_read": read,
    }


def format_explain(rows: list[tuple[str, dict[str, Any], dict[str, Any]]]) -> str:
    """One line per query: shipped vs scoped plan facts (pure)."""

    def part(facts: dict[str, Any]) -> str:
        access = "GIN" if facts["uses_gin"] else ("SEQ" if facts["seq_scan_on_chunks"] else "other")
        if facts["uses_gin"] and facts["seq_scans"]:
            access = "GIN+SEQ"
        ms = facts["execution_ms"]
        return (
            f"{access:<5} {f'{ms:.1f} ms' if ms is not None else '-':>10} "
            f"hit {facts['shared_hit'] if facts['shared_hit'] is not None else '-':>7} "
            f"read {facts['shared_read'] if facts['shared_read'] is not None else '-':>7}"
        )

    lines = [f"{'kind':<22} | {'shipped':<38} | {'scoped':<38}"]
    lines += [f"{kind:<22} | {part(a)} | {part(b)}" for kind, a, b in rows]
    return "\n".join(lines)


def _load_queries(path: str) -> tuple[list[Query], str]:
    payload = json.loads(Path(path).expanduser().read_text())
    return [Query(**q) for q in payload["queries"]], payload["collection"]


def command_ties(args: argparse.Namespace) -> int:
    """D10's settle-first count, over the shipped lexical query (shell)."""
    queries, collection = _load_queries(args.queries)
    queries = sample_per_kind(queries, args.sample, SEED)
    config = guarded_config()
    pool = config.search.lexical_candidate_pool
    cut = arm_fetch_limit(PRODUCTION_DEPTH)
    stats: dict[str, list[dict[str, Any]]] = {}
    with get_engine(config.database.url).connect() as conn:
        revision = active_revision(conn, collection)
        sql = text(
            lexical_sql(int(revision.embedding_profile_id), text_config=LEXICAL_TEXT_CONFIG)
        )
        for query in queries:
            rows = conn.execute(
                sql,
                {
                    "query": query.query,
                    "collection": collection,
                    "chunk_profile_id": revision.chunk_profile_id,
                    "extractor_profile_id": revision.extractor_profile_id,
                    "pool": pool,
                    "k": pool,  # every in-scope pool row, not just the arm's cut
                },
            ).fetchall()
            stats.setdefault(query.kind, []).append(tie_stats([float(r.rank) for r in rows], cut))
    print(f"{len(queries)} queries, pool {pool}, arm cut {cut}")
    print(format_ties(summarise_ties(stats)))
    return 0


def command_explain(args: argparse.Namespace) -> int:
    """C7's evidence: the shipped lexical query against the scoped one (shell)."""
    from cementic.db import LEXICAL_INDEX_NAME

    queries, collection = _load_queries(args.queries)
    queries = sample_per_kind(queries, args.sample, SEED)
    config = guarded_config()
    pool = args.pool or config.search.lexical_candidate_pool
    rows: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    with get_engine(config.database.url).connect() as conn:
        revision = active_revision(conn, collection)
        profile = int(revision.embedding_profile_id)
        for query in queries:
            params = {
                "query": query.query,
                "collection": collection,
                "chunk_profile_id": revision.chunk_profile_id,
                "extractor_profile_id": revision.extractor_profile_id,
                "pool": pool,
                "k": arm_fetch_limit(PRODUCTION_DEPTH),
            }
            # Two passes, the first discarded: whichever variant ran first
            # would otherwise warm the GIN and heap pages the second reads,
            # tilting its read/hit/ms columns.
            facts = []
            for measured in (False, True):
                for variant in ("shipped", "scoped-lexical"):
                    sql = lexical_sql_for(variant)(profile, text_config=LEXICAL_TEXT_CONFIG)
                    plan = [r[0] for r in conn.execute(text(explain_statement(sql)), params)]
                    if not measured:
                        continue
                    if args.plans:
                        print(f"--- {query.kind} / {variant}\n" + "\n".join(plan), flush=True)
                    facts.append(plan_facts(plan, LEXICAL_INDEX_NAME))
            rows.append((query.kind, facts[0], facts[1]))
    print(format_explain(rows))
    print(
        "C7 anti-scope: a scoped variant that shows SEQ above has lost GIN access, and "
        "raising the pool only postpones starvation. GIN+SEQ keeps GIN on the chunks but "
        "scans another table: read --plans for which."
    )
    return 0


def command_pair(args: argparse.Namespace) -> int:
    """Pair ranks files, per kind, into one verdict (shell over `pair_ranks`).

    `--also BASE VAR` adds another query file's pair: the rule pools every
    query set, and Phase 2 scores two files. With more than one pair, each
    kind is labelled `<n>:<baseline stem>:<kind>`, numbered by position so
    same-named files in two folders stay two sets. Every file must share the
    first one's depth and pool, every pair must compare the same two variants,
    and no query file may be pooled twice.
    """
    pairs = [(args.baseline, args.variant), *(tuple(p) for p in getattr(args, "also", None) or [])]
    paths = [(Path(b).expanduser(), Path(v).expanduser()) for b, v in pairs]
    try:
        first = load_rank_settings(paths[0][0])
        first_var = load_rank_settings(paths[0][1])
        for base, var in paths:
            settings_b, settings_v = load_rank_settings(base), load_rank_settings(var)
            check_comparable(first, settings_b)
            check_comparable(first, settings_v)
            if (settings_b["variant"], settings_v["variant"]) != (
                first["variant"],
                first_var["variant"],
            ):
                raise ValueError(
                    f"{base} / {var} compare variant {settings_b['variant']!r} with "
                    f"{settings_v['variant']!r}; the first pair compares "
                    f"{first['variant']!r} with {first_var['variant']!r}: one verdict, one variant"
                )
        contents: list[frozenset[tuple[str, ...]]] = [
            frozenset((r["query"], r["kind"]) for r in load_rank_file(b)) for b, _ in paths
        ]
        shared = pooling_overlap(contents)
        # Inside the try: a variant over other queries, or a bad rank in it,
        # is a refusal on stderr, not a traceback.
        pairing: dict[str, dict[str, Any]] = {}
        for n, (base, var) in enumerate(paths, start=1):
            for kind, row in pair_ranks(load_rank_file(base), load_rank_file(var)).items():
                pairing[f"{n}:{base.stem}:{kind}" if len(paths) > 1 else kind] = row
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 1
    print(format_pairing(pairing))
    if shared:
        print(format_overlap(shared, contents))
    if args.json:
        verdict = adoption_verdict(
            {kind: (r["better_top10"], r["worse_top10"]) for kind, r in pairing.items()}
        )
        print(json.dumps({"kinds": pairing, "verdict": verdict}, indent=2, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="draw query sets from the corpus")
    build.add_argument("-c", "--collection", default="papers")
    build.add_argument("-n", type=int, default=60, help="queries per set")
    build.add_argument(
        "-o",
        "--out",
        default=None,
        help=f"default eval/queries.json for the control build only (the legacy kinds, "
        f"default seed, -n {CONTROL_N}, -c {CONTROL_COLLECTION}); every other build "
        f"defaults to {HARD_OUT_DIR}/hard-queries.json, and will not replace an "
        "existing file there unless -o names it",
    )
    build.add_argument(
        "--kinds",
        default=",".join(LEGACY_KINDS),
        help=f"comma-separated, from {', '.join(BUILD_KINDS)}; 'hard' is title plus every "
        f"A3 kind. Only {', '.join(LEXICALLY_UNREACHABLE_KINDS)} are checked to be "
        "unreachable by the lexical arm; title-dropped, title-reordered and paraphrase "
        "measure title recall and may still match lexically. `paraphrase` writes the "
        "titles-only file for the blind agent",
    )
    build.add_argument(
        "--seed", type=int, default=SEED, help="document draw and typo seed (default: SEED)"
    )
    build.set_defaults(func=command_build)

    paraphrase = sub.add_parser(
        "paraphrase",
        help="add the blind agent's paraphrases to a query file",
        description="Add the blind agent's paraphrases to a query file, in place. "
        "The answers file is JSON of the form "
        '{"build_token": "<copied from the titles file>", '
        '"items": [{"id": "para-0001", "paraphrase": "..."}]}. '
        "The token is the SHA-256 of the titles `build` wrote; the command refuses an "
        "answers file whose token differs from the titles and key files, because ids "
        "are bare positions and answers from another build would key to the wrong "
        "papers. A paraphrase that is the title again, a blank one, a repeated id and "
        "an unknown id are rejected and counted.",
    )
    paraphrase.add_argument("-q", "--queries", default=f"{HARD_OUT_DIR}/hard-queries.json")
    paraphrase.add_argument(
        "--answers", required=True, help="JSON the blind agent wrote (format above)"
    )
    paraphrase.add_argument("--titles", default=None, help="titles-only input `build` wrote")
    paraphrase.add_argument("--key", default=None, help="id -> gold key `build` wrote")
    paraphrase.set_defaults(func=command_paraphrase)

    perturb = sub.add_parser("perturb", help="add perturbed phrase sets to a query file")
    perturb.add_argument("-q", "--queries", default="eval/queries.json")
    perturb.set_defaults(func=command_perturb)

    score = sub.add_parser("score", help="score the active revision against a query file")
    score.add_argument("-q", "--queries", default="eval/queries.json")
    score.add_argument(
        "--depth",
        type=int,
        default=DEFAULT_DEPTH,
        help=f"per-arm fetch limit and returned list length (default {DEFAULT_DEPTH}; "
        f"`cementic search` ships {PRODUCTION_DEPTH})",
    )
    score.add_argument(
        "--lexical-pool",
        type=int,
        default=None,
        help="override search.lexical_candidate_pool for this run "
        "(the shipped value is the config default)",
    )
    score.add_argument("--json", action="store_true", help="also emit machine-readable totals")
    score.add_argument(
        "--variant",
        choices=LEXICAL_VARIANTS,
        default="shipped",
        help="lexical-arm SQL to score, swapped in-process (default: the shipped query)",
    )
    score.add_argument(
        "--ranks-out",
        default=None,
        help="write per-query gold ranks here (outside the repo), for `pair`",
    )
    score.set_defaults(func=command_score)

    ties = sub.add_parser("ties", help="how often ts_rank ties among a query's lexical matches")
    ties.add_argument("-q", "--queries", default="eval/queries.json")
    ties.add_argument("--sample", type=int, default=None, help="queries per kind (default: all)")
    ties.set_defaults(func=command_ties)

    explain = sub.add_parser("explain", help="EXPLAIN ANALYZE: shipped vs scoped lexical query")
    explain.add_argument("-q", "--queries", default="eval/queries.json")
    explain.add_argument("--sample", type=int, default=3, help="queries per kind (default 3)")
    explain.add_argument("--pool", type=int, default=None, help="override the candidate pool")
    explain.add_argument("--plans", action="store_true", help="also print each full plan")
    explain.set_defaults(func=command_explain)

    pair = sub.add_parser("pair", help="paired sign test of two `score --ranks-out` files")
    pair.add_argument("baseline", help="ranks file of the shipped path")
    pair.add_argument("variant", help="ranks file of the variant")
    pair.add_argument(
        "--also",
        nargs=2,
        action="append",
        metavar=("BASELINE", "VARIANT"),
        help="another query file's ranks pair, pooled into the same verdict (repeatable)",
    )
    pair.add_argument("--json", action="store_true", help="also emit machine-readable counts")
    pair.set_defaults(func=command_pair)

    arms = sub.add_parser("arms", help="cache both arms' pre-fusion candidates per query")
    arms.add_argument("-q", "--queries", default="eval/queries.json")
    arms.add_argument("-o", "--out", default=DEFAULT_ARMS_CACHE)
    arms.set_defaults(func=command_arms)

    ablate = sub.add_parser("ablate", help="score rank-1 policies against the arms cache")
    ablate.add_argument(
        "-a",
        "--arms",
        action="append",
        default=None,
        help=f"an arms cache (default {DEFAULT_ARMS_CACHE}); repeat to pool several "
        "query files into one A5 verdict",
    )
    ablate.add_argument(
        "--depth",
        type=int,
        default=PRODUCTION_DEPTH,
        help=f"returned list length (default {PRODUCTION_DEPTH}, what `cementic search` ships)",
    )
    ablate.set_defaults(func=command_ablate)

    compare = sub.add_parser("compare-models", help="embedding models head to head")
    compare.add_argument("-c", "--collection", default="papers")
    compare.add_argument("-n", "--documents", type=int, default=COMPARE_DOCUMENTS)
    compare.add_argument("-o", "--out", default=COMPARE_DIR)
    compare.add_argument(
        "--models",
        default=",".join(MODELS),
        help=f"comma-separated, from {', '.join(MODELS)}; must include {BASELINE_MODEL}",
    )
    compare.add_argument("--port", type=int, default=11557)
    compare.set_defaults(func=command_compare_models)

    riders = sub.add_parser("riders", help="score chunking riders 2b/2c/2e against fresh v2-moe")
    riders.add_argument("-o", "--out", default=COMPARE_DIR)
    riders.add_argument("--port", type=int, default=11557)
    riders.add_argument(
        "--dry-run", action="store_true", help="print the census and cost estimate; embed nothing"
    )
    riders.set_defaults(func=command_riders)

    fuzzy = sub.add_parser("fuzzy", help="score fuzzy lexical fallbacks against the live database")
    fuzzy.add_argument("-q", "--queries", default="eval/queries.json")
    fuzzy.add_argument("-o", "--out", default="~/.cache/cementic-waves/fuzzy-records.json")
    fuzzy.add_argument(
        "--kinds", default=",".join(FUZZY_KINDS), help="comma-separated query kinds to score"
    )
    fuzzy.add_argument(
        "--estimate-only", action="store_true", help="time a trigram probe scan and stop"
    )
    fuzzy.add_argument(
        "--no-trigram",
        action="store_true",
        help="skip the trigram scan (~15 min per query unindexed); score relaxed OR only",
    )
    fuzzy.set_defaults(func=command_fuzzy)

    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
