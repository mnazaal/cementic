# cementic — architecture & design

<!-- session-handoff:begin (2026-11-30, corrected 2026-12-01) -->
## Where the work stands

**Corrected 2026-12-01** (the Phase 2 runs finished this session; the lines
below replace the 2026-11-30 entry point, runs table and open decisions).

**Entry point:** Wave A, Phase 2 is done, rebuild included. Read "Phase 2
verdicts, 2026-12-01" under "Wave A", then start Phase 3: production fixes for
A5 (tie order in `combine`) and D10 (lexical secondary key), and a new
edit-distance lane for A4, each test-first in its own reviewed lane. Phase 3
ends with a merge, a service restart, and a live re-score checking that the
deployed code matches the variant.

**State:**
- Runs: all Phase 2 runs are done; files and logs in `~/.cache/cementic-phase2/`.
  `LOG.md` does not exist in this repo; results live under their items here.
- `src/` is unchanged since `e7c5cb5`. The service runs it and needs no restart.
- Agent commits are made in the clone `~/.cache/cementic-a3fix3`
  (`claude/a3-builder-fix` is merged; docs go on a fresh `claude/*` branch). The clone `~/.cache/cementic-phase2-docs` is gone.

**Environment quirks (agent sessions):**
- **Sandbox exclusion.** The live script runs outside the sandbox only as the
  bare command `uv run python scripts/measure_retrieval_quality.py ...`, from
  the main checkout. A redirect (`> log`), `&&`, `cd` or an env prefix breaks
  the match, and it then fails with "Connection refused". Run it in the
  background; stdout lands in the harness task log, so copy that to
  `~/.cache/cementic-phase2/logs/`.
- **Write limits.** The sandbox cannot write `~/.local/share` (the excluded
  script can). A `cp` out of it was refused.
- **Branches and history.** The commit hook refuses non-`claude/*` refs and
  merge commits, so integrate by rebasing onto a `claude/*` branch. Commit in
  a clone under `~/.cache/`, then `git fetch <clone> claude/x:claude/x` back.
  The user fast-forwards `main`. Make the clone with `git init <dir>`, then
  `git -C <dir> fetch file://<main checkout> main:refs/remotes/origin/main`
  and `git -C <dir> switch -c claude/x origin/main`: a plain `git clone`
  creates a local `main` (refused), and fetching history straight into
  `claude/x` is refused because old commits carry a `Co-Authored-By` trailer.
- **zsh.** Write `"${t}:..."`, not `$t:c...` (zsh reads `:c` as a modifier).
- **Tests.** Run them with the main `.venv/bin/python` and
  `PYTHONPATH=<tree>/src`. Run PG tests bare:
  `uv run pytest -m pg <abs tree>/tests/integration -q -p no:cacheprovider -o pythonpath=<abs tree>/src`.
  Run a clone's unit tests with cwd in the clone (one test resolves a
  relative path against cwd) and with
  `TIKTOKEN_CACHE_DIR=~/.local/share/cementic/tiktoken` (the sandbox points
  tiktoken at an empty temp cache and cannot download). Three
  `test_embedding_runtime` tests fail in the sandbox on a model download.

**Resume checks:**
```
git -C ~/projects/cementic log -1 --oneline main            # expect 7009de0 or later
git -C ~/projects/cementic branch --no-merged main           # agent branches still to integrate
sha256sum ~/.local/share/cementic/eval/hard-queries*.json   # registered 5724f927...2a5e94f; rebuilt 2d9ff801...78f52d
ls ~/.cache/cementic-phase2/ ~/.cache/cementic-phase2/logs/ # 6 ranks files, 2 arms files, logs
cementic status && cementic doctor                          # run bare; expect workers running, doctor ok
```
<!-- session-handoff:end -->

## Decision log

**Migrated 2026-08-23; this section is now a pointer.** The eight entries it held
were three different kinds of thing, and keeping them together made a register
that duplicated the code:

- **Code decisions** — context manager over decorator, the narrowed
  `EXTRACTION_VERSION`, the deferred imports — already live against the code they
  explain (`_reporting_db_errors`'s docstring, `profiles.py`, `config.py`). A
  comment beside the thing it explains cannot drift from it; a separate register
  can, and these had already become copies.
- **Project policy** — `notes/` gitignored, no backwards-compatibility
  obligation, the 3.12 floor — moved to README's "Decisions worth knowing", which `6df8ab9` later removed
  (`git show 6df8ab9^:README.md`, line 907).
- **Scheduling** — why Batch C ran before Batch A, why a characterization test
  preceded the refactor — deliberately dropped. They were about sequencing one
  piece of work and answer nothing six months out.

The two parked items that had revisit conditions moved to `TODO.md`'s "Parked,
with a trigger", because nothing here was watching for them.

### 2026-10-22 — decisions from the audit interview

Each entry is a question a later reader would ask. All are **live**. Each names
the execution-order step that carries it out.

- **Why does one execution order hold the audit, the CLI audit and retrieval?**
  Three live orders gave no single answer to "what next", and they interact.
  The worker fixes should land before the Phase 2 rebuild re-extracts the
  corpus. The lexical-arm change has to wait for 2a so it doesn't confound the
  model comparison. And the systemd copy wants the `cementic run` group from the
  CLI audit. *Rejected:* two cross-linked tracks, which is two live plans; and
  parking CLI steps 2-6, which drops `cementic run` and the search document id.
- **Why both an attempt cap and out-of-process extraction for poison PDFs?** A
  cap stops the crash loop cheaply but cannot see a hang, since a hang never
  crashes. Only a child process with a timeout and an rlimit catches hangs, and
  it also closes the hostile-PDF exposure. *Rejected:* cap only, which leaves
  hangs and the security item; isolation only, which still loops on a crash
  outside extraction.
- **Why does the repo ship a copy of the live systemd unit instead of owning
  it?** User's call: dotfiles stay untouched. *Accepted cost:* two copies that
  can drift. *Rejected:* the repo owns the unit and dotfiles symlink to it
  (couples dotfiles to the checkout); deleting `packaging/systemd` (users write
  their own). *Revisit when:* the two copies differ in anything other than
  paths.
- **Why only a docs warning about the default Postgres password?** It is a
  single-user tool, and generating a password per install couples
  `init postgres` to the user config and needs a migration note. *Revisit
  when:* cementic is documented for shared machines.
- **Why pin tiktoken's cache directory rather than vendor the encoding or count
  with the server?** Pinning is small and survives reboots. Vendoring adds about
  1.7 MB of an OpenAI-hosted file with unclear redistribution terms. Counting
  with the server would make `chunk` need a running server and would move every
  chunk boundary, forcing a full re-chunk. *Accepted cost:* the first run after
  install still needs the network once.
- **Why do `status` and `collection list` stay separate after the audit flagged
  the overlap?** The 2026-09-10 measurement still holds: `collection list` is
  about 2x cheaper because it skips the worker and daemon probes. Reaffirmed,
  not reopened.
- **Why does `llama_cpp.verbose` leave the runtime fingerprint?** This reverses
  the 2026-08-23 line under "Deliberately not done" that said it "correctly
  stays in the runtime fingerprint". The audit found the cost that line missed.
  Two processes whose configs differ only in verbosity compute different aliases
  and kill each other's daemon on every search. Verbosity stays a launch
  argument, so a reused daemon just keeps the log level it started with.
  Agent-decided during the plan write-up, not asked in the interview.
- **Why tag 0.3.0?** HEAD is 144 commits past `v0.2.0` and `uv tool` installs
  from HEAD, so the version string currently means nothing. CHANGELOG keeps its
  tag-time policy.

### 2026-10-23 — decisions from the next-steps interview

All **live**. Each names the plan section that carries it out.

- **Why is the Phase 2 rebuild gated on a measurement now?** With 2a closed on
  v2-moe, no model change rides the rebuild, so its ~108 h buys only the
  riders 2b, 2c and 2e, whose effect nobody has measured. The riders are scored
  together as one harness arm first ("Retrieval Phase 2" → "Rider
  measurement"). *Rejected:* rebuilding unmeasured (108 h on an unknown gain);
  dropping the rebuild (de-hyphenation and boundaries would never reach the
  existing corpus); per-rider arms (about 3x the harness time, and the riders
  ship together anyway).
- **Why is the rider arm's control fresh v2-moe, not the stored vectors?**
  *Reason superseded the same day by the entry below; the choice stands.*
  Agent correction to the interview question, which said "stored". On sample
  `8d3c95f989f5`, fresh v2-moe at 320 beat its own stored vectors on 99 phrase
  queries and lost 9 (p = 2.6e-20), so any freshly embedded arm beats stored on
  re-embedding drift alone. Fresh v2-moe at 320 without riders isolates the
  riders.
- **Correction: the 99/9 was a scoring defect, not drift.** `score_arm`
  dropped the 21 chunks fresh v2-moe refused (dot-leader tables of contents,
  hub vectors that outrank the gold) from the fresh arm only. Scored on the
  pool every arm embedded, fresh against stored is 20/15, p = 0.50, and every
  embedded chunk has cosine >= 0.9997 between the two. The fresh control still
  stands, for a different reason: the riders arm is a fresh embedding of
  re-chunked text, and the fresh arm is the same pipeline with the riders
  switched off.
- **Why does 0.3.0 wait for everything?** User's call: one release after the
  whole execution order, including the rebuild if the riders pass. *Rejected:*
  releasing after the CLI track, which would ship the output-contract changes
  sooner. *Accepted cost:* the breaking output changes sit unreleased on main
  for weeks.
- **Why is fuzzy matching scheduled?** A one-character typo returns zero
  lexical rows and recall@10 0.233, and that is the case a person searching
  their own library from memory hits most. It gets a measurement, then a
  choice or a recorded floor. *Rejected:* closing at 0.233 unmeasured; leaving
  it unowned.
- **Why does the user run the gate after every wave?** The sandbox cannot
  reach PostgreSQL, and the schema retrofits and the embed planner are pg-only
  behaviour. One `check.sh` per wave catches a pg regression inside the wave
  that caused it. *Rejected:* one gate at the end, which would mean bisecting
  across all waves.

### 2026-10-23 — decisions from the Wave A gate

All **live**.

- **Why does extraction isolation ship on a missed wall-clock rule?** User's
  call. The 200-PDF ratio was 1.0535 against a pre-registered 1.05; the
  rule's own fallback (one long-lived child) was already in. The overhead is
  ~4.5 ms per document, against seconds of embedding per document in a real
  run, and a colder pass measured 1.019. *Rejected:* best of four repeats (the
  bar already sat between two runs); isolation off by default (gives up the
  memory limit and timeout on untrusted PDFs that the rule was pricing).
  *Recorded as a miss*, not a pass ("Extraction isolation").
- **Why no full fuzzy run?** The trigram arm is an unindexed scan at ~879 s
  per query, unshippable whatever its recall, and the run would take ~14.6 h.
  Agent-decided: measure relaxed OR alone, and keep trigram open only as an
  indexed candidate ("Fuzzy matching").

### 2026-11-17 — decisions from the second audit

All **live**. Each names the section of "Execution order — open items" that
carries it out.

- **Why repair the retrieval evidence before the data-integrity defect?** The
  retrieval work is hours and decides whether the Phase-2 rebuild (2.3M vectors,
  ~108 h) is worth running at all; the pipeline repair is a day and gates nothing
  behind it, and a rebuild spent on a ranking rule whose evidence is circular
  would have to be run twice. *Rejected:* corruption-first, on the argument that
  silent content loss outranks a weak measurement — true in the abstract, but two
  of that defect's three doors are already fixed and the third is detected by a
  regression nobody has written, while the measurement error is unbounded and
  currently trusted. *Revisit when:* a live document is found stranded by B1;
  then stop and repair. *Corrected 2026-11-18:* doctor's predicate would in fact
  **see** it — seeded, its own SQL counts 1 for a live source stranded that way
  and 0 for a deleted one, so the safety net covers B1's shape while the source
  is live. What it does not cover is a *deleted* source (by design) and a
  stranding with a NULL or mismatched hash.
- **Why does one order replace the 11-13 order instead of sitting beside it?**
  Two live orders give no single answer to "what next", and the 11-13 one
  carried items this audit refuted or upgraded. Its technical detail is preserved
  under the closed record rather than deleted, because those failure scenarios
  are Wave B's test specification. *Rejected:* appending a dated second order,
  which is how a plan stops answering anything.
- **Why is the 392-document observation closed as not-a-defect?** Every one is a
  source the user deleted: the file is gone from disk, the source row says
  `deleted`, and no deleted source owns a chunk. The corpus is clean and
  `doctor` is right to exclude them. *Rejected:* widening `doctor`'s predicate to
  catch them — it would report correct deletions as damage forever.

- **Why did Wave B run before A3, when the order puts A first?** A3's end
  condition is a scored number and needs the embedding server, which that
  afternoon was failing its own embed probe and timing out a batch; B needed
  SQLite and an injected exception. The order encodes value, not what can be
  executed in the hour, and recording the swap is what keeps the document and
  the branch from disagreeing. *Rejected:* writing A3's builder and calling the
  item done without its measurement — a builder with no number is the shape of
  defect A1 exists to catch. A3 is next for that reason alone.

### 2026-11-24 — decisions from the sandbox session

- **Why did C1-C3, C10, C11, D1 and D2 run before A3?** The agent session's
  sandbox gives each command a private network, so PostgreSQL (127.0.0.1:5432,
  connection refused) and the embedding server were unreachable, and A3 needs
  both. User's call, answering the question "how should I proceed?" with
  "Sandbox-safe fixes first (Recommended)". Each of these items had an executed
  reproduction and needed only SQLite and CliRunner. *Rejected:* running A3's
  commands outside the sandbox (the user would have to exclude them and start
  the daemon); writing A3's builder without its number (the 2026-11-18 entry
  above rejects that). A3 is still next.
- **Why is A5 measured but not implemented?** Agent-decided. Honouring the tie
  promise changes the lexical-lead ranking (18 of 60 rare-token gold ranks
  improve on the cached arms). Wave A's standing rule is that ranking does not
  change while it is being measured, and A3 is unmeasured.

### 2026-11-24 — decisions from the parallel-lanes interview

After the user's gate run on `claude/audit-wave-c` passed (lockfile, ruff,
mypy, unit, integration and integration-pg all ok), the open items were
split by what each needs to reach: the sandbox only, a scratch `*_test`
PostgreSQL, or the daemon plus the live corpus.

- **Wave A is deferred; A3 is no longer next.** *Superseded 2026-11-26: the
  user resumed Wave A (decision log, "Wave A interview").* The user chose "Defer Wave A"
  over handing them scripts or authorising agents to start the daemon. That
  deferral also parks the items that must wait for A3: A4, A5's decision, D10,
  C7, the supervised tiny-corpus run and the rebuild decision. **Consequence:**
  B1-B4's repairs reach the live corpus at the next `cementic start`, and the
  closure rules' supervised run, which should come before that start, is
  parked with Wave A. Until the run is done, starting the service applies
  repairs that have no production check.
- **Agents get PostgreSQL by a sandbox exclusion.** The user chose "Exclude
  pytest -m pg" over writing PG tests blind or parking them. This unblocks D8
  and C6 with failing-test-first evidence against `*_test` databases only.
  *Accepted cost:* agent-written test code runs outside the sandbox.
- **Lanes land as one stack.** The user chose "One integration branch":
  reviewed lane branches are rebased in order onto `claude/audit-integration`,
  and the user runs one gate and one `--ff-only` merge.

### 2026-11-25 — decisions made inside the lanes (agent-decided)

Each was taken to close an item's end condition, and an independent review
read each one. None was put to the user, because each had a default the
user would most likely have accepted.

- **`--check` gates on doctor's whole embedding runtime** (model, daemon,
  server binary), not the daemon alone. A missing model therefore fails
  `--check` even while a daemon serves; doctor fails it too.
- **The command extractor keeps the worker's environment minus
  `CEMENTIC_DB_*`**, because operators' wrapper scripts may need the rest. The
  PDF child gets an allow-list.
- **No `PR_SET_DUMPABLE`.** The environment scrub stops accidental leaks, not a
  compromised parser running as the same user; the docs say so.
- **SQLSTATE class 53 (out of resources) backs off** rather than failing the
  document. Transient errors (40001, 40P01, 57014, 55P03) are retried for up to
  3 claims, reusing `MAX_INTERRUPTED_CLAIMS`.
- **The B5 marker is its own table**, not a column. A column on
  `pipeline_revisions` would miss revisions created after the watcher stamped
  it. The marker gates only the worker's building→ready step.
- **The vector-table drop is bounded (5 s `lock_timeout`), and every cleanup
  sweeps.** An unbounded drop held the profile lock and queued readers behind
  it. A bounded drop without a sweep orphaned tables, which the round-2 repair
  did until review caught it.
- **Profile identity refuses an existing model it cannot read.** A
  missing model keeps the old `unreadable:<path>` placeholder. Persisting a
  placeholder for a model that exists would fork the profile and re-embed. The
  first version of this refusal also refused missing models and broke six PG
  tests; it was narrowed.
- **`fused_score` not added and `EmbeddingProvider` kept** (D13), both
  recommended by the lane with evidence: the first would change the documented
  search JSON shape for a display nicety, and the second has three test fakes
  and seven annotated modules.

### 2026-11-26 — decisions from the Wave A interview

Wave A resumes. The user chose "(b)" (2026-11-26, "lets go with (b) but before
making any changes please make a comprehensive plan"). That option was
described as: the agent runs the measurement script against the live corpus
itself, under a sandbox exclusion, rather than handing the user each run.

- **Only merged code runs outside the sandbox.** The user chose "Main checkout
  only" over a dedicated clone the agent keeps. The exclusion covers
  `scripts/measure_retrieval_quality.py` in the user's checkout, so every new
  measurement subcommand is reviewed and merged before its first live run.
  **Consequence:** the plan batches all measurement code into one merge, and
  ranking changes are measured as variants inside the script, so the "after"
  numbers need no production change merged first. *Rejected:* a dedicated
  clone, which saves merge round trips but runs unreviewed code unsandboxed.
- **New query sets live outside the repo.** The user chose "Outside the repo
  (Recommended)": they go in `~/.local/share/cementic/eval/`, and PLAN.md
  records each file's SHA-256, seed and per-kind counts. The repository is
  public and `eval/queries.json` already publishes 360 queries from the user's
  library. *Rejected:* committing them, which publishes more titles, filenames
  and phrases; untracking `queries.json`, which removes nothing from history.
  *Accepted cost:* no one but the user can reproduce Wave A's numbers.
- **Paraphrased titles are written by a blind agent, plus rules.** The user
  chose "Blind agent, plus rules (Recommended)": a separate agent sees only
  each title (no paper text, no search results) and writes one paraphrase, and
  rule-based variants sit alongside. *Rejected:* rule-based only (measures word
  overlap, not recall from memory); the user writing about 20 (realistic but
  too few for a sign test).
- **Agent-decided, recorded for review:** every live connection the script
  opens is read-only (`default_transaction_read_only`), so Postgres refuses
  writes. `fuzzy`, which needs `CREATE EXTENSION pg_trgm`, therefore refuses
  to run, and a trigram index needs its own user approval.

### 2026-11-30 — the Wave A adoption rule's metric

The rule "beat shipped by a paired sign test at p < 0.01 on the target set and
do not lose on the others" named no metric, and A5's tie-break cannot move
rank 1. The user chose both recommended options (2026-11-30, structured
question):
- **Metric: "Any-rank top 10".** A query is better or worse when its gold rank
  moves at all within the top 10; ranks past 10 compare equal. *Rejected:*
  recall@1 for C7/D10 with any-rank for A5 (two metrics in one rule);
  recall@10 hit/miss (too few discordant pairs to reach p < 0.01).
- **Pass rule: "Pooled win, no set loses".** Pooled over every query set,
  better > worse at p < 0.01, and no single set worse > better at p < 0.05.
  *Rejected:* the A3 sets only (small n); a target set per item (judged
  after the 2026-11-24 A5 data had been seen).
- Applies to A5, C7 and D10. `pair` and `ablate` print the verdict line.
- **Caveat, for whoever reads the verdicts:** the rule was set after the
  2026-11-24 A5 probe had been seen. On that stale, pre-fallback arms cache,
  `ablate` already reads A5 PASS, 18/0 entirely from the rare-token set, which
  is answerable by construction. Only the Phase 2 reading on fresh arms counts.

### 2026-12-01 — decisions from the Phase 2 verdicts

The user answered "1a,2a,3a" (2026-12-01) to three lettered options; the
option texts as offered:
- **A4: "Accept it: open an edit-distance lane, measured as a variant under
  the adoption rule."** The 0.8 threshold was agent-proposed; it is now the
  user's. *Rejected:* "Document the limit only: no new lane."
- **D10: "Ship the secondary key unless it loses: it is for reproducibility."**
  *Rejected:* "Follow the rule: it failed, so it doesn't ship."
- **A3 builder: "Fix the builder now: keep the hyphen in real compounds, fix
  the acronym split, drop numeric-only identifiers. Then rebuild A3 and
  re-score the affected kinds."** *Rejected:* recording the defect and fixing
  it later (the agent's recommendation). Agent-decided inside the fix: a
  line-break join is decided by what documents other than the gold spell
  (joined form only → join, hyphenated only → hyphen, neither or both →
  candidate refused), not by a dictionary.

## Design principles

- **Functional core, imperative shell.** Pure functions (extraction, chunking,
  SQL builders, resolvers, fingerprints) are kept separate from the
  side-effecting shells (database, embedding daemon, file watcher, CLI).
- **Select by data, not by `if` chains.** Each pluggable thing — embedding
  provider, extractor, ANN index method — owns everything about itself and is
  chosen through a registry keyed by data. Adding one is a single registry
  entry; call sites never branch on a type/provider name. (Open for extension,
  closed for modification.)
- **Mechanism vs policy.** Versioning, the warm daemon, and artifact storage are
  mechanism; *which* model / extractor / index to use is policy expressed in
  config.
- **Pipeline stages are also filters.** `extract | chunk | embed` are
  stdin/stdout filters, so a single document can be run end-to-end with no
  database. **Narrowed 2026-09-10** from "Unix composability": the chain has no
  exit — nothing ingests embedded JSONL and `search` always derives its own
  vector — and it cannot get one, because a cementic vector is only meaningful
  inside a revision that pins three profiles and their fingerprints. These are
  debugging and export tools, not a composable loop. See "Decided — the CLI surface after the `llm`
  audit".

## Scale context

The target is no longer an estimate: the corpus was surveyed on 2026-08-24 at
22,246 PDFs / 592,248 pages, which at 3.65 chunks/page is **~2.16M vectors**.
The numbers behind that (query latency, embedding and extraction throughput,
GPU rates, HNSW memory) were in README's "Measurements behind the defaults" until `6df8ab9`
removed it (`git show 6df8ab9^:README.md`);
the design consequence is everything under Key seams below:
per-embedding-profile vector tables, a `diskann` seam for when memory binds
before latency does, versioned revisions so a model or chunking change builds in
the background and promotes atomically, and a warm llama.cpp server shared by
indexing and search.

## Key seams (the pluggable registries)

### Embedding provider — `embedding_runtime.py`

- `EmbeddingRuntimeSpec` carries model + runtime identity. Providers are
  self-describing: `embedding_dim`, `distance_metric`, `format_document` /
  `format_query`, `embed_batch`, `describe()`.
- `_PROVIDER_FACTORIES` maps provider name → factory; `create_provider(spec,
  config)` is the single resolver every caller uses.
- The runtime spec flows into the embedding profile, so changing the model
  re-versions the revision automatically.
- Implemented: `llama-cpp` (a warm local llama.cpp server). Adding a provider
  (remote API, sentence-transformers, a multimodal model) is one
  `_PROVIDER_FACTORIES` entry plus one branch in `runtime_spec_from_config`.

### Extractor — `extract.py`

- `ExtractorSpec` (name, version, handled extensions) + the `_EXTRACTORS`
  registry keyed by name.
- Pure resolvers: `supported_extensions()`, `extractor_for(path, config)`, and
  `extract_document(path, config)` — the single dispatch the worker and the
  `extract` CLI both call.
- Per-file-type backend choice via the `[extraction.backends]` config map (e.g.
  `pdf = "docling"`); an unset type falls back to the registry default, and a
  backend that can't handle the type raises a clear error.
- Implemented: `pymupdf4llm` (`.pdf`), `plaintext` (`.txt` / `.md` /
  `.markdown`). Adding a document type or an alternative tool for an existing
  type is one registry entry.
- The watcher (`source_watcher.py`) is content-type-driven: `_should_process` and
  `_scan_existing` filter on `supported_extensions()` rather than a hardcoded
  `*.pdf`.

### ANN index — `index_strategies.py` + `vector_store.py`

- `_INDEX_STRATEGIES` (hnsw / diskann) builds the index DDL via
  `build_index_ddl`; the `index.method` config selects it
  (`supported_index_methods()` lists the choices).
- Each embedding profile gets its own fixed-dimension `embedding_vectors_p{id}`
  table, which is what lets DiskANN work.
- Rebuilding a profile's index reconciles it to `index.method` (a stale-method
  index is dropped first, since `CREATE INDEX IF NOT EXISTS` alone would keep the
  old one); it never re-embeds. Search tunes for the index that actually exists,
  not the configured method, so a config change is never silently mis-applied.

### Versioned revisions — `revisions.py` + `profiles.py`

- Immutable, content-fingerprinted extractor / chunk / embedding profiles. A
  pipeline revision ties one of each together.
- Change propagation: model change → reuse text + chunks, re-embed only;
  chunking change → reuse text, rechunk + re-embed; extractor change → rebuild
  all three.
- Revision states: `target → building → ready → active → retired/superseded`.
  `cementic collection promote` flips `active` atomically.
- Failure handling: a failed extract/chunk/embed is terminal *within* a worker run,
  so the build still reaches `ready` (it never spins re-trying the same failure).
  `requeue_interrupted_artifacts` re-queues failed/interrupted rows on the next
  `cementic start`, giving transient failures another attempt. Documents marked
  `deleted` by the watcher are excluded from selection, revision counts, and search.

## Pipeline as composable filters — `cli.py`

`extract` / `chunk` / `embed` are thin stdin/stdout wrappers over the *same* pure
functions the worker calls — no per-document shell-out, so there are two entry
points to one core. They let you debug a single document end-to-end without a
database, test stages in isolation, or pipe a stage to an external tool.

Their JSONL is not the stored shape, so do not read it as a picture of the
database: the filter emits `index` where `chunks_v2` stores `chunk_index`, it
carries no document identity, and it keeps the whitespace chunks the worker
drops and renumbers. The CLI step "Rename the filter's chunk index key" closes
the key-name half of that.

### Markdown as the text intermediate representation

Every document type is normalized to Markdown/text, then chunked, then embedded.
This is the right default and matches mature RAG tooling: one normalized
representation ⇒ one chunker + one embedder, fully composable, and Markdown keeps
lightweight structure (headings, lists, tables, code) that aids chunking and
retrieval while staying plain text — which a *text* embedding model needs anyway.

Caveat: it assumes a text embedder. Genuinely multimodal embedding (a vision
model over a figure or page image) can't pass through Markdown without losing
signal, so images get two options: (a) image → OCR/caption → Markdown (lossy, but
reuses the whole pipeline — cheap) or (b) a parallel path: image → multimodal
embedder (no Markdown, different chunk semantics). The current seams support (a)
today and can grow (b) as a separate extractor + provider pair. So "Markdown IR"
is the contract for the *text* extraction family, not a universal law; per-type
backend choice is what raises text-extraction quality (e.g. docling/marker) where
it matters.

## Execution order — open items

**OPEN, 2026-11-17; the single live order.** Audit ran 2026-11-17; the first two
slices landed 2026-11-18 (`dc4960e`..`351041f`), which is what `git log` will
show against any date here. It replaces the 2026-11-13 follow-up order, whose
technical detail is preserved below in "Closed execution record". One live
order, because two of them answered "what next" twice.

**Status.** Wave A's measurement controls and all of Wave B are repaired and
verified (A1, A2, B1-B4). On 2026-11-24, C1, C2, C3, C10, C11, D1 and D2 were
repaired on `claude/audit-wave-c` and reviewed by an independent pass; the
follow-up `24afe1e` was reviewed too (its one finding fixed in `b93402e`).
A5 was measured but not decided. On 2026-11-24/25 parallel agent lanes
repaired C4-C6, C8, C9, the C11 residual, B2b, B4, B5, D3-D5, D7, D8, D11,
D12 and parts of D6 and D13 on `claude/audit-integration`; see **Lane
outcomes, 2026-11-25**. Still open (2026-11-26): Wave A from A3 on, resumed
by the user and planned in **Wave A plan, 2026-11-26**; C7 and D10, which that
plan carries; D9's index-recall half; and the context-fit script's route. The 2026-11-17
audit re-ran the 11-13 findings on a green baseline, confirmed six of them,
refuted two, and added seven; a 2026-11-18 second pass swept the six lane
reports against this list and found **fifteen findings that had never been
entered** — they are C8-C10 and D8-D13 — plus one a lane had cleared and
re-execution restored (C11). It also corrects two claims this document made
itself: the stranded-chunkings predicate and B4's walk. A fresh-eyes review of
the repairs found four more, three in the repairs themselves (A1's `changed`
column, a vacuous SQLite assertion in B3, the ablation's column drift), all
fixed with tests before this was written. Two waves came first: **A** decides whether the retrieval
numbers mean anything — hours, and it gates a 108 h rebuild — and **B** stops the
pipeline losing content. B ran first on the day, for the reason in the decision
log; nothing about its priority changed.

**Grades.** **executed** — the code was called on an isolated input (SQLite, a
scratch `*_test` database, injected exceptions, CliRunner, mocked dependencies:
stated per item). **source-traced** — the failure path was read and not run.
Neither means repaired, reviewed after repair, or reproduced against the live
corpus. Unqualified module references are under `src/cementic/`; test modules
named without a directory are under `tests/unit/`.

**Baseline, 2026-11-17, this checkout** (`pi/audit-handoff` @ `bf1297f`; app code
= `main` @ `ad9bf86`), environment Python 3.13.14:

| Check | Outcome |
| --- | --- |
| `uv lock --check`, `ruff check src/ tests/`, `mypy src/` | clean |
| non-PG suite | 1488 passed, 134 s |
| PG suite (`-m pg`) | 77 passed, 86 s — Postgres 18.3 was reachable, so the tests the 11-13 audit had to deselect ran |
| branch coverage | 90% (`extract_child.py` 0%, `render.py` 74%, `db.py` 78%) |
| live corpus, read-only | 24,533 documents, 2,423,430 chunks, 26 GB, one active revision |

Artifacts: `~/.cache/cementic-audit-2026-11-17/` — `probe_edit_revert.py`,
`tests-nopg.log`, `tests-pg.log`, `coverage.log`, `doctor.json`, `status.json`,
`ablate-with-baselines.log`, `tests-nopg-after-a1a2.log`.
Source references are at `ad9bf86`; follow the named symbols when lines move.

### Lane outcomes, 2026-11-25

Branch `claude/audit-integration` @ `3dce0b3` (44 commits on `16c15b1`). Every
item was written test-first in its own lane and reviewed by a pass that did not
write it. Each review's findings were repaired and the repairs reviewed again,
three rounds in all. Gate at `3dce0b3`, run by the agent: ruff and mypy clean
(`src/`, `scripts/`); unit 1591 passed; integration non-pg 99 passed; pg 92
passed, none skipped. Persisted identity is unchanged for a readable model:
the extractor, chunk, embedding and embedding-runtime profile fingerprints for
the real config match `main` (`ad9bf86`); executed, digest cache redirected to
a scratch dir. So deploying re-extracts, re-chunks and re-embeds nothing.

| Item | Outcome | Commits |
| --- | --- | --- |
| C4 | DB-URL and driver-error credentials masked at every rendering site, worker logs included | `b9e3174` `74bc23f` `a2be649` |
| C5 | `status` adds `daemon_managed`; "healthy" no longer contradicts "stopped" | `4f4234d` `09a42a2` |
| C8 | `embedding status --check` exits 1 when doctor fails model, daemon or binary | `c8fc810` `15a1cb8` |
| C11 residual | doctor names the probe that failed after `SELECT 1` | `ceb5466` `61f6454` `baabb5d` |
| C6 | per-profile advisory lock plus recheck; drop bounded by `lock_timeout`; every cleanup sweeps unreferenced vector tables; doctor warns on orphans | `8fd39d1` `393d802` `a269f17` |
| C9 | systemd unit reads the configured port before backgrounding; docs name what `stop` leaves | `8dd020a` `3f23c5b` |
| B4 | the four other delete paths are walked by a test | `b7822d7` |
| B5 | `collection_scans` marker holds the building→ready transition mid-scan; promote ignores it; a missing table reads as no scan | `67558ef` `9ce294e` |
| B2b | write-back errors classified by SQLSTATE; transient ones retried (3 claims), connectivity and class-53 errors back off; `status` shows `retried` | `9c02715` `9ce294e` |
| D3 | daemon alias follows the model's bytes; cache failures never change a digest; an existing unreadable model is refused for profile identity | `c48f9f5` `a421ab8` `8ec3ea3` `34ec64b` `5246869` `3dce0b3` |
| D4 | `stop` holds `start.lock`, and says so while waiting | `5ed4aed` `0c19096` |
| D5 | extraction child: allow-listed env, own session, group kill; reads no config file | `0b02c75` `c53129f` `b3a54af` `7088905` |
| D7 | dev tools in a dependency group; wheel CI job runs `config init` and `init postgres` | `22d7612` |
| D8 | 8 PostgreSQL cascade tests, one per chunk-delete path | `e6e889b` |
| D11 | 512 MiB cap at every read; command extractor under `RLIMIT_AS`/`RLIMIT_FSIZE`, minus `CEMENTIC_DB_*` | `889215f` `0c19096` `5e4fa5d` |
| D12 | `scripts/` in ruff and mypy; the measurement scripts are AST-identical apart from annotations | `169cfdb` |
| D6 (part) | non-object state file, three doc claims fixed | `a1cded9` |
| D13 (part) | one version source, 3.13 classifier, promote drains deferred cleanup on any failure | `e3235d0` `597daa9` `cea4bf3` |

**D6 and D13 closed 2026-11-25** on `claude/leftovers` (`90f131e` shared file
hasher, stored hashes byte-identical; `72d81cf` truncation reported only when a
row past `--limit` exists; `2144326` one registry entry per index method, DDL
identical; `bb7fcd0` two subsumed CLI tests removed; `1408aab` SQLite
integration job on 3.12 too, unrun in CI), reviewed with no defects; the rest
were already fixed by the commits in the table. **Still open:**
`scripts/measure_chunk_context_fit.py` calls `/extras/tokenize/count`, which
llama-server answers with HTTP 404 (executed in the trial run below; `/tokenize`
answers 200), and its identity and tail-detection flaws need a daemon to fix.
**Decided by the user 2026-11-26: the model-digest cache is never pruned**
("ok sure (a)"): it grows one short entry per model-file change, and any
pruning rule can change a returned digest, which forks the embedding profile.
The limitation it carries, a same-size swap with a restored mtime keeping the
old identity, is documented for users in `docs/configuration.md` ("Choose an
embedding runtime") with the remedy (delete the cache file).

**Supervised tiny-corpus trial, 2026-11-25** (`~/.cache/cementic-trial/run.sh`,
isolated: `cementic_trial_test`, its own data dir, daemon port 11556). The first
run, on `1408aab`, failed at `cementic start`: on a fresh database the watcher
and worker both ran `CREATE EXTENSION IF NOT EXISTS`, which checks the catalog
before locking, and the watcher died on a duplicate key. Present since the
extension step was written, not from this round; existing databases never hit
it. Fixed on `claude/schema-race` (`13298db`, `36f11a7`): extension and table
creation hold the schema advisory lock the retrofit pass already used; the PG
regression (4 concurrent `create_tables` on a fresh `*_test` database, 3 rounds)
failed 3 of 4 before the fix, and fails on `pg_type` with only the table-step
lock removed. Both commits reviewed with no defects. The re-run on `36f11a7`
passed all 12 checks: start→ready→promote, four paraphrased searches each
ranking its file first (one PDF), `status`, `doctor`, `embedding status`, and
`collection remove` dropping its vector table with no orphan left. This
satisfies the closure rules' supervised run for every worker and runtime repair
on this branch.

**Deploy consequences** (all executed or read in review):
- Every running daemon's alias changes once, so the next start restarts it.
  Stop and start the whole service together, so that an old worker and a new
  daemon do not keep restarting each other.
- The next start runs `CREATE TABLE collection_scans`; nothing else changes
  in the schema.
- The first `collection promote` or `collection remove` after deploy drops
  every vector table already orphaned in the live database. Run `doctor` first
  to see them listed under `orphan_vector_tables`.
- `extraction.memory_limit_mb` (default 8192) now also caps `command`
  extractors' address space. A JVM run with a large `-Xmx` needs a higher
  value or 0.
- The PG sandbox exclusion `uv run --extra dev pytest -m pg *` stops matching,
  because the `dev` extra is gone; the replacement is `uv run pytest -m pg *`.

**Accepted residuals:** `redact_text` leaves `password=a&b=X` (read as two
keys) and a bare `token=`/`Bearer` value, and backtracks quadratically on a
very long run of quotes or `)` after a key. The extraction child can still read
`/proc/<ppid>/environ` as the same user (no `PR_SET_DUMPABLE`). Statement
timeouts are retried at full cost up to the cap. A model path that is already gone when
identity is computed (a dangling symlink, or the gap in a delete-then-write
replacement) still reads as "not downloaded" and gets the `unreadable:`
placeholder, as on `main`; refusing it would break the fixture-driven PG
tests that rely on a missing model.

### Wave A — repair the retrieval evidence before reading it

**Wave A plan, 2026-11-26** (agreed with the user; decisions in the decision
log, "Wave A interview"). Ranking and candidate changes are measured as
variants inside the script before any production code changes. The user is
the only wait: one merge after Phase 1, one merge plus a restart after
Phase 3.

*Phase 1 — tools, in parallel sandbox lanes, one reviewed integration branch,
merged by the user.* Each lane starts from `main` on a `claude/*` branch,
writes failing tests first, and has an independent review. PG tests run under
the existing `uv run pytest -m pg *` exclusion, against `*_test` databases
only.
1. Query builders (A3): new kinds, i.e. identifier variants (`InstantNGP` /
   "instant ngp"), 1-2-word typos, phrases the text configuration cannot
   match, and a `paraphrase` kind loaded from a file. Output goes to
   `~/.local/share/cementic/eval/`. A builder test runs on a scratch
   database.
2. Diagnostics and variants (C7, D10, context-fit):
   - a `ties` subcommand, D10's settle-first count;
   - an `explain` subcommand, C7's `EXPLAIN (ANALYZE, BUFFERS)` of the current
     versus the scope-filtered lexical query;
   - `score` variants for C7's scoped lexical arm and D10's secondary sort
     key;
   - the read-only connection guard;
   - `scripts/measure_chunk_context_fit.py` switched to `/tokenize`. The trial
     run 2026-11-25 got HTTP 200 there and 404 on `/extras/tokenize/count`.
3. Tie order (A5): the leading-arm tie-break as an `ablate` policy, so it is
   decided offline from the arms cache.
4. Re-embed re-check: does A1's `UNRANKED` scoring fix change the 2026-10-23
   rider FAIL? Work from `~/.cache/cementic-waves/` (`rider-arm.log` and the
   caches beside it). If a live re-run is needed, it joins Phase 2.
   **DONE 2026-11-30: the FAIL stands, the re-embed stays parked.** Re-scored
   offline from the cached arms with `main` @ `697bdb3`; the output is
   identical to the 2026-10-23 log, digit for digit
   (`~/.cache/cementic-waves/rider-arm-rescore-2026-11-30.log`, 14 s). The
   fix cannot move this verdict: the rule is `paired_at_1`, which counts only
   rank 1, and neither the old "one past the pool" credit nor `UNRANKED` is
   rank 1. No live re-run joins Phase 2.

The pre-registered rules land in the same merge, before any data: A4's typo
fallback, A5's tie order, and C7 and D10 are each adopted only if they beat
the shipped path by a paired sign test at p < 0.01 on their target set and do
not lose on the other sets.
**Metric settled 2026-11-30** (decision log, "the Wave A adoption rule's
metric"): gold-rank movement within the top 10, pooled over every set at
p < 0.01, no set worse at p < 0.05. Recall@1 could not serve: a leading-arm
tie-break never moves rank 1.

**Phase 1 built, 2026-11-30, on `claude/wavea-integration`** (three lanes,
rebased linear, each reviewed by a fresh agent and repaired; repairs reviewed).
What Phase 2 needs to know:
- Every live connection the script opens is read-only, `Searcher` included. Its
  search-lease write is refused and swallowed, so a running worker does not
  see `score` as search traffic.
- `score --variant shipped|scoped-lexical|lexical-tiebreak --ranks-out <file>`
  writes per-query ranks outside the repo; `pair <base> <variant>` runs the
  sign tests per kind and prints the rule's verdict, and refuses files scored
  at a different `--depth` or lexical pool, or below depth 10. The rule pools
  every query set, and Phase 2 scores two files (`eval/queries.json` and the
  A3 set), so the verdict is read from ONE call:
  `pair <control base> <control var> --also <A3 base> <A3 var>`. Likewise A5:
  `ablate -a <control arms> -a <A3 arms>`, at the default depth 10. `ties` and `explain` are D10's and C7's diagnostics; `explain`
  output embeds query text, so redact it before quoting here.
- `build --kinds hard` emits `identifier-split`, `typo-1word`, `typo-2word`
  and `phrase-unmatchable`, whose gold the shipped lexical arm cannot return
  (neither the exact match nor the relaxed fallback reaches it), plus
  `title-dropped`, `title-reordered` and `paraphrase`, which are title recall
  under imperfect memory and are NOT lexically filtered. Output defaults to
  `~/.local/share/cementic/eval/hard-queries.json`; build refuses any path in
  the repo except the control's own rebuild.
- Paraphrases: `build` writes a titles-only file and a separate key file, both
  carrying a build token. Give the blind agent the titles file alone; its
  answers must echo the token, or `paraphrase` refuses them.
- A5: `ablate` carries `shipped_lead_tiebreak` (and lexical/vector controls).
  Offline on the 2026-09-23 arms it reproduces the 2026-11-24 probe exactly.
- A4 has no variant: Phase 2 measures recall on the typo sets, and an
  edit-distance path would be a new lane if that number calls for one.

*Phase 2 — live runs, by the agent, serial, a few hours.* Every run is read-only
and uses the live daemon on port 11555.
1. Baseline: `score` on `eval/queries.json` at HEAD. The cached arms date from
   2026-09-23, before the lexical fallback.
2. `build` the new sets, then the blind paraphrase agent, then record each
   file's SHA-256.
3. `score` every set; `arms`; `ties`; `explain`.
4. Each variant scored on the same files; `ablate` offline.

**Phase 2 pre-registration, 2026-11-30** (agent-written and committed before
any Phase 2 number; the rule itself is the user's, decision log "the Wave A
adoption rule's metric"). Files: the control `eval/queries.json` (360) and
the A3 set `hard-queries.json` (built at the default seed, `-n 60`), each
scored per variant with `--ranks-out`; every verdict comes from ONE pooled
`pair ... --also ...` or `ablate -a ... -a ...` call (depth 10).
- **Oracle check, first.** On the lexically unreachable kinds
  (`identifier-split`, `typo-1word`, `typo-2word`, `phrase-unmatchable`),
  `lexical_only` recall@10 must be exactly 0, by construction. Anything
  above 0 means the builder or its predicate is broken. No verdict is then
  read off the A3 set.
- **A5, tie order.** Prediction: PASS, with the pooled win almost entirely
  from rare-token, as on the stale cache, and little movement elsewhere.
  *Rival:* rare-token is answerable by construction. A PASS that rests on it
  alone is reported as such beside the verdict. Decision: the rule.
- **C7, scoped lexical arm.** Prediction: FAIL, with near-zero movement. The
  corpus has one collection, so starvation needs superseded revisions'
  chunks to fill the pool. `explain` is predicted to keep GIN access.
  Decision: the rule, and a production fix only if `explain` also shows GIN
  kept and no new SEQ.
- **D10, lexical secondary key.** `ties` is predicted to confirm ties: fewer
  distinct ranks than matches on rare-token and the typo kinds. The variant is
  predicted to move queries in both directions about equally, so FAIL.
  *Conflict, for the user before Phase 3:* D10's own entry wants the key for
  reproducibility, not recall, and under this rule it would not ship.
- **A4, single-word typos (descriptive; agent-proposed threshold, for
  review).** Prediction: shipped recall@10 on `typo-1word` is between 0.2 and
  0.6, about `vector_only`'s, because the lexical arm cannot reach the gold.
  Decision: if shipped recall@10 on `typo-1word` or `typo-2word` is below
  0.8 (clean rare tokens score 0.983), an edit-distance fallback becomes a new
  lane, measured as a variant under the rule. Otherwise the limit is
  documented.
- **A2's phrase question (descriptive).** On `phrase-unmatchable`, predicted
  `vector_only` ≈ shipped, with `lexical_only` at 0. This shows only that
  vector lead is right where the text config cannot match. How often real
  typed phrases fall on either side is a property of the user's queries,
  which no constructed set measures.

**A3 set as built, 2026-11-30** (recorded before it was scored).
`~/.local/share/cementic/eval/hard-queries.json`, 480 queries, SHA-256
`5724f927d7a90d3f215c161286e7e5bcde5d75632a5631a6b85c692a92a5e94f`, seed
20260918. Each kind has 60: `title`, `identifier-split`, `typo-1word`,
`typo-2word`, `phrase-unmatchable`, `title-dropped`, `title-reordered`,
`paraphrase`.
- `build --kinds hard`, 914 s, over 24,085 live documents.
- Candidates tried per 60 accepted: identifier-split 1,174; typo-1word
  3,730; typo-2word 3,054; phrase-unmatchable 5,253.
- Before `paraphrase`, the file's SHA-256 was `dfe81222…958474`.
- Paraphrases: a blind agent read only the titles file (60/60 accepted). The
  answers are at `~/.cache/cementic-phase2/paraphrase-answers.json`.
- Corpus change first: one duplicate filename blocked `build` (the
  `.orphans/` copy of a paper also at the library root). On 2026-11-30 the
  user moved that copy out of the library ("(a)").

**Phase 2 verdicts, 2026-12-01** (read against the pre-registration above;
the user's decisions are in the decision log, "Phase 2 verdicts"). Inputs: the
registered A3 file (SHA `5724f927…`) and `eval/queries.json`, 840 queries
pooled. Ranks files and full output: `~/.cache/cementic-phase2/`, logs under
`logs/` (`ablate-pooled.log`, `pair-scoped-lexical.log`,
`pair-lexical-tiebreak.log`, `ties-control.log`, `ties-hard.log`,
`explain-control.log`, `arms-*.log`, `score-*.log`). Tree: `main` at `7009de0`,
`src/` unchanged since `e7c5cb5`.
- **Oracle check: PASS.** `lexical_only` recall@10 is 0.000 on all four
  unreachable kinds, so verdicts may be read off the A3 set.
- **A5, tie order: PASS, as predicted.** Pooled any-rank top 10: 18 better,
  0 worse, p = 7.6e-06; no set worse at p < 0.05. All 18 are control
  rare-token queries, which are answerable by construction (the registered
  rival stands beside the verdict). Recall@1 does not move; rare-token MRR
  0.717 → 0.734. Next: Phase 3 production fix (implement the tie order in
  `combine`, with a test).
- **C7, scoped lexical arm: FAIL, as predicted.** 4 better, 2 worse, p = 0.69,
  all on rare-token. `explain` keeps GIN and adds no new SEQ (rare-token is
  GIN+SEQ under both shipped and scoped). No production fix.
- **D10, lexical secondary key: FAIL under the rule, as predicted; ships by
  the user's decision.** 1 better, 2 worse, p = 1. `ties` confirms ties on
  rare-token (86.7% of queries have tied matches). The predicted ties on the
  typo kinds cannot be observed: typo-1word matches lexically for 1 of 60
  queries, typo-2word for 0, by construction. The user decided 2026-12-01 that
  the key ships unless it loses; 1/2 at p = 1 is not a loss, so it goes to
  Phase 3 for reproducibility.
- **A4, single-word typos: prediction missed in size, held in mechanism.**
  Shipped recall@10: typo-1word 0.050, typo-2word 0.183 (predicted 0.2-0.6).
  Shipped equals `vector_only` on both, as predicted. The miss was the assumed
  `vector_only` level: on clean control rare-tokens it is 0.067. Both are below
  0.8, which the user accepted as the threshold on 2026-12-01, so an
  edit-distance fallback opens as a new lane, measured as a variant under the
  rule. *Caveat:* the source tokens are each document's longest rare tokens,
  mostly author names, affiliations and headers; how often users type such
  tokens with a slip is not measured.
- **A2's phrase question: no reading.** Observed `vector_only` 0.100,
  shipped 0.083, `lexical_only` 0, as predicted, but the set is defective
  (next bullet).
- **A3 set defects, found by reading it after scoring.** `phrase-unmatchable`:
  30 of 60 queries hold a non-word from a real compound joined at a line break
  (`physicsconstrained`); the "lexical arm cannot reach it" filter selects for
  exactly those joins. `identifier-split`: 16 of 60 are grant numbers, DOIs or
  dates, plus encoded data and wrong acronym splits (`cact us`). Fixed on
  `claude/a3-builder-fix` (`2fe1f53` plus three repair commits after three
  independent reviews; the last repair is the third reviewer's own executed
  variant). Known leaks, accepted: `GoogLeNet` and `ComplEx` still split into
  syllables, since the rule uses no dictionary. A second
  reviewer observed that a kept compound hyphen leaves the gold holding n-1
  of n lexemes, so the typo fallback reaches it and the candidate is refused:
  in practice the corpus vote refuses wrong joins rather than emitting
  hyphenated queries.
- **Rebuilt kinds, descriptive only (2026-12-01).** `build --kinds
  identifier-split,phrase-unmatchable` at `06672f7`, seed 20260918, 2,487 s,
  into `~/.local/share/cementic/eval/hard-queries-rebuilt.json` (SHA-256
  `2d9ff801…78f52d`); candidates tried 2,147 and 12,753 per 60 accepted. Logs:
  `build-rebuilt.log`, `arms-rebuilt.log`, `ablate-rebuilt.log`. Oracle check
  PASS (`lexical_only` recall@10 0.000 on both). Recall@10, registered set →
  rebuilt:

  | kind | shipped | `vector_only` |
  |---|---|---|
  | identifier-split | 0.067 → 0.133 | 0.067 → 0.133 |
  | phrase-unmatchable | 0.083 → 0.217 | 0.100 → 0.250 |

  A2's phrase question now reads: where the text configuration cannot match,
  `vector_only` leads shipped (any-rank 6 better, 0 worse); shipped never gave
  the lexical arm rank 1 on these 120 queries. The `ablate` A5 line printed on
  this file is not a verdict (rule above). Residual defects, by reading:
  `phrase-unmatchable` 7 of 60 still hold a joined non-word (missing spaces
  next to math symbols, not line-break joins) and 3 start or end on half a
  broken word; `identifier-split` has no 4-digit runs left, but about 20 of 60
  are random strings short enough to pass the 4-part cap. **Rule for the rebuild,
  set before it runs:** the verdicts above stand as read from the registered
  set; the rebuilt `identifier-split` and `phrase-unmatchable` are scored
  descriptively only (shipped, `vector_only`, `lexical_only`, oracle check)
  and do not re-open A5, C7 or D10.

*Phase 3 — decisions and fixes.* Each verdict is written here, under its item,
against its rule. Passing items get production fixes in parallel reviewed
lanes, then a merge and a service restart. A live re-score then checks that
the deployed code matches the variant.

*Parked, each needing its own approval:* the ~108 h re-embed (unless item 4
reopens it), D9's churned-versus-fresh index recall, and any trigram index.

A1-A3 are hours of work and they decide whether the Phase-2 rebuild (2.3M
vectors, ~108 h) is worth running at all. The rule already in force stands: fix
the scoring controls first, and do not change ranking or candidate generation
while measuring.
**A1 and A2 are done; A3-A5 are not, and Wave B ran before them** (2026-11-18):
A3's end condition needs the embedding server, which was failing its own probe
while B needed nothing but SQLite and an injected exception. See the decision
log entry for the day; A3 is next on the list for that reason alone.

**A1. Repair the harness's scoring controls.** `scripts/measure_retrieval_quality.py`.
**DONE 2026-11-18.** `UNRANKED` replaces "one past the pool" for an absent gold
and for a refused query, `summarise` credits nothing for it, `shared_pool([])`
returns no rows, `score_arm` scores rows it has none of as `UNRANKED` instead of
raising in numpy, and the `fuzzy` table gained a `fired` column. Seven failures
on the previous code, five of them new tests and two rewritten assertions that
had pinned the credit (`gold_rank_and_margin` "ranks last", `score_arm` "ranks
after the others").
Historical numbers scored through the old credit path are unknown, not wrong:
re-score the cached comparisons before relying on them.
The three defects it closed, so a later reader can tell what changed: an
absent gold took the rank after the pool (`gold_rank_and_margin`), a refused
query did the same (`score_arm`), and the `fuzzy` table's `changed` column was
structurally 0 for the row it called `shipped` because that row is the control
(`fuzzy_lexical`).
**The first version of this fix repeated the same defect it was closing**, caught
by the fresh-eyes review the same day: `changed` counts queries whose *ranking*
moved, and a typo query's relaxed lexemes usually hit documents the vector arm
already ranked — so the row read "fires on 0 queries" while the rule fired
constantly. `fired` now counts the arm changing, `changed` stays as the visible
relocation, and a test pins the fires-but-does-not-move case. The same review
found the ablation's rendered columns drifting right of their headings (header
widened, rows not), fixed with an alignment test.

**A2. Score the strongest fair baseline.** **DONE 2026-11-18.** `POLICIES` now
carries `vector_only` (the vector arm alone, deduplicated and cut to depth) and
`lexical_only`, with four regressions pinning that each is one arm's order and
that a single-arm row can win or lose. First paired result, `ablate` over the
cached arms at `~/.cache/cementic-lead-arms.json` — **cached 2026-09-23, i.e.
pre-fallback, so the rows describe that snapshot, not HEAD**; they are all scored
on the same cached arms, which is what the pairing needs:

| set (n=60) | shipped r@1 / r@10 | vector_only | lexical_only | shipped vs vector_only | shipped vs lexical_only |
| --- | --- | --- | --- | --- | --- |
| rare-token | 0.633 / 0.983 | 0.017 / 0.083 | 0.650 / 0.983 | 56 better, 1 worse, p=8e-16 | 0 better, 19 worse, p=4e-06 |
| title | 0.783 / 0.867 | 0.783 / 0.883 | 0.050 / 0.083 | 0 better, 3 worse, p=0.25 (tie) | 48 better, 0 worse, p=7e-15 |
| phrase | 0.117 / 1.000 | 0.117 / 0.250 | 0.967 / 1.000 | 50 better, 0 worse, p=2e-15 | 0 better, 53 worse, p=2e-16 |

What it settles and what it does not. **Hybrid beats plain vector top-k by a
wide, significant margin on both lexical-favourable sets** — the project's
central claim survives the comparison it never had. It does **not** survive as a
claim about routing: on the phrase set the lexical arm *alone* takes rank 1 on
0.967 against the shipped rule's 0.117, losing 53 of 60 queries to a rule that
hands rank 1 to the vector arm. Two readings the data cannot separate, and A3 is
what separates them: either `lexical_should_lead` is wrong for multi-word
queries a person would type verbatim, or the phrase set is lexical-favourable by
construction and the shipped rule is right for real queries. `shipped` gave rank
1 to the lexical arm on 59 of 360 queries.

**A3. Build query sets the lexical arm cannot already match.** `is_known_item:1078-1089`
requires gold to be an exact `plainto_tsquery` match and the match set to be ≤5
documents (`MAX_MATCHING_DOCUMENTS=5`, `:144`), using the predicate the lexical
arm itself uses (`vector_store.py:165-178`). So the 60 rare-token and 60 phrase
queries are answerable by construction, and 0.047→1.000 is a ceiling, not a rate.
A2 sharpened the stakes: the phrase set is also where the shipped routing rule
loses rank 1 to the bare lexical arm, so this set decides whether that is a
routing defect or an artefact of how the queries were drawn.
Add kinds whose gold is *not* an exact FTS match: case/hyphen-joined identifiers
(`InstantNGP` → `instant ngp`), a paraphrase of a title, a single-word typo, and
a multi-word verbatim phrase whose tokens the text configuration *cannot* match
(hyphenated or unicode-mangled), which separates A2's two readings directly.
**Store them in a new file, not in `eval/queries.json`**: the checked-in set is
the control for every historical number.
**Anti-scope:** no `pg_trgm` without a GIN index — a full trigram scan is ~879 s
per query over 2.3M chunks (costed 2026-10-23). **Ends when** `build` emits the
kinds with a builder test on a scratch database and `score` reports shipped vs
`vector_only`/`lexical_only` paired on them.

**A4. Decide the single-word typo path from A3's number.** With share 0.6,
`relaxed_tsquery:110-135` returns the input unchanged at one lexeme and a
conjunction at two, so only ≥3-lexeme queries relax; there is no edit-distance
path in `src/` (executed: `(["kalmna"],0.6) == 'kalmna'`). A one- or two-word
typo is unmeasured today. **Anti-scope:** do not change exact-query or phrase
behaviour; the 0.233→0.650 for 3+ word phrases stands. **Ends when** a measured
recall exists on the A3 typo set and the decision is recorded — extend the
fallback, or document the limit as accepted.

**A5. Settle `combine`'s tie promise.** `hybrid.py:74-83` says ties are left to
the caller; the `sorted` over a vector-first dict resolves them toward the vector
arm (executed: `combine(v, l, lead="lexical")` = `[200, 100, 101, 201, …]`, so
lexical rank 2 loses position 3 on an exact `1/62` tie). Nothing pins it either
way: `tests/unit/test_hybrid.py:50` asserts `1/(RRF_K+1) == 1/(RRF_K+1)`, a tautology
that says the test file has read the problem and not tested it. Implement the
promise with a test, or correct the docstring — decided against A2's paired
ablation for lexical-lead queries, not by preference. **Ends when** code and
docstring agree and a test pins the tie order.
**Measured 2026-11-24, not yet decided.** The probe
(`~/.cache/cementic-audit-2026-11-17/probe_a5_ties.py`) ran the cached arms
(`~/.cache/cementic-lead-arms.json`, **2026-09-23, pre-fallback**). It compared
`combine` against a variant that breaks exact ties by the leading arm's rank,
and counted queries whose gold rank moved, paired:

| set | lead | gold better | gold worse |
| --- | --- | --- | --- |
| rare-token (n=60) | shipped | 18 | 0 |
| rare-token (n=60) | lexical | 18 | 0 |
| phrase (n=60) | lexical | 2 | 0 |
| phrase-dropped (n=60) | lexical | 6 | 0 |
| phrase-reordered (n=60) | lexical | 2 | 0 |
| title (n=26 with both arms) | lexical | 0 | 3 |
| every set | vector | 0 | 0 |

Vector-lead is unchanged by construction, since today's order already breaks
ties toward the vector arm. Honouring the promise would therefore be a ranking
change for lexical-lead queries, and Wave A's rule forbids that while A3 is
unmeasured. The data favours implementing it, with two caveats. The rare-token
set is answerable by construction, which is A3's objection. The arms predate
the fallback. **Next:** decide after A3, or by the user's call; until then the
docstring is still wrong.

### Wave B — stop the pipeline losing content

One shared defect: the invariant `purge_all_chunks` states at
`revisions.py:407-421` — *emptying a chunking must invalidate it, or the work
never re-opens* — was applied by the paths that call it and skipped by two
neighbours. Fixed at the doors, not with a new layer: the helper was already
right.
**B1-B4 DONE 2026-11-18** (except B4's walk, see below). Four regressions in
`TestEveryPurgeReopensTheWork` (`tests/unit/test_pipeline_worker.py`), each red
against the unpatched source (checked by stashing the source change and
re-running) and green after. Non-PG suite 1503 passed, PG suite 77 passed,
ruff and mypy clean.

**B1. Edit-and-revert strands a document while the revision reports complete.**
`_purge_superseded_chunks:293-345`, `_write_back_extraction:774-810`,
`_step_chunk:864-1009`. **Executed 2026-11-17** through the real functions: seed
indexed A, write back B, then A before chunking — the chunking stayed `done`
with hash A, owned 0 chunks, `_step_chunk` returned False, `revision_is_complete`
returned True. Same class found live on 2026-09-07 (2 of 23,064 papers).
**Fixed:** the purge now clears `source_content_hash` on the chunkings whose
chunks it deleted, in the same transaction, so the claim re-opens and the row
leaves `chunked_done` until it is genuinely re-chunked. A *failed* chunking keeps
its hash — `chunked_scope` counts failures by hash equality, so clearing it would
convert a settleable revision into a wedged one. The review measured that claim
per state on 2026-11-18: it holds when the failed chunking's hash **matches** its
extraction (the state `_fail_artifact` creates, where clearing drops `chunked_failed`
to 0 and completion becomes unreachable), and is inert when the hash is stale,
where the row is uncounted either way.

**B2. A failed extraction write-back keeps serving the superseded text.**
`_step_extract:668-773` (the failure branch at `:762-771`) and
`_fail_artifact:811-863` with the scopes at
`revisions.py:105-135`. **Fixed:** `_fail_artifact` now clears `content_hash` and
calls `purge_all_chunks` for an extraction, in the same session that stamps it
failed — the row stops naming text it cannot vouch for, and the previous version
stops being served. `revision_is_complete` may still return True with a reported
failure, which is the designed outcome; `promote` refuses it without `--force`.

**B2b. OPEN — which database failures retry instead of becoming document
failures.** B2 makes the failure honest, not rare: a deadlock or statement
timeout still turns one document terminal for the run, where a retry would have
succeeded. **Unbuilt because it changes what a document failure means** and needs
its own per-exception-class tests (serialization vs data vs connectivity). **Ends
when** the classification exists with tests for each class and `status`
distinguishes retried from failed; no generic back-off framework.

**B3. A chunking write-back failure wedges the revision.** `:998-1007` with
`revisions.py:156-183`: `_fail_artifact(ChunkedDocument)` dropped `total_chunks`
to 0 while `done_embeddings` stayed 2, so `done + failed == total_chunks` was
unreachable and the row was never re-claimed. **Fixed:** the chunking's chunks go
with it, so both sides settle to 0 and the failure is reported as
`chunked_failed`; `requeue_interrupted_artifacts` re-opens it on the next
`cementic start`. The SQLite regression proves the chunk delete and the
settleability; it cannot prove that the removed chunks took their embeddings and
vectors, because SQLite enforces no foreign keys — that is D8, and the review
caught the first version of this test asserting `0 == 0` as though it were proof.

**B4. Check the rule at every door, once.** **PARTLY DONE 2026-11-18:** the
property test `test_no_door_leaves_a_counted_chunking_with_no_chunks` covers the
superseded purge, and it asserts what `chunked_scope` counts (done *and*
hash-matched *and* empty) rather than "no done row owns no chunks", which a
legitimately empty document fails. The other four delete sites
(`revisions.py:437,801`, `source_watcher.py:358`, `collections.py:168`) were
*read* on 2026-11-17 and each invalidates its chunking; none is walked by a test.
**Ends when** the walk is a test rather than a reading — no production SQL, no
re-embedding, no watcher restart.

**B5. A revision can reach `ready` before the initial scan finishes.**
`revision_is_complete:271-291` counts documents the watcher has registered so
far, and the watcher registers them one at a time with no scan-complete marker,
so draining the first N looks like finishing. Promotion re-checks and refuses and
the all-zero case is refused outright, so this misleads rather than corrupts.
Source-traced; carried unexecuted from the 2026-08-24 review. **Ends when** the
counts distinguish a finished scan from a drained prefix — a scan-complete
marker, not a timeout — with a regression that starts a scan and asserts no
`ready` transition happens mid-scan.

### Wave C — make the operational surface truthful

- **C1 — `collection remove <typo> --force` exits 0.** `cli_collection.py:50-55`
  prints `status: not found` and returns; every sibling exits 1 through
  `require_known_collection` (`cli_shared.py:162-175`). **Executed** against a
  seeded scratch database: `remove no-such --force` → exit 0,
  `promote no-such` → exit 1. **Fix:** `raise typer.Exit(1)` in the not-found
  branch. **Ends when** that branch exits 1 and a CLI test pins it. **Repaired 2026-11-24 (`95bd142`); an independent review found no defect.** Exit 1 with
  `require_known_collection`'s stderr message; the unit and SQLite integration
  tests that pinned exit 0 were rewritten and fail on the old source.
- **C2 — `status --json` exits 0 where text `status` exits 1.** `cli.py:629-656`
  vs `:668-681`, failure signal at `render.py:414-417`; the human branch's own
  comment explains why exit 0 is wrong and the JSON branch never got the rule.
  **Executed:** human 1, JSON 0 with `health.error` set — reproduce with
  `patch("cementic.status_service.check_health", side_effect=RuntimeError)`
  through `typer.testing.CliRunner` on `app`. **Fix:** share one failure predicate
  between the two modes' exit decisions, keep the JSON body parseable with
  `health.error` intact. **Ends when** both modes fail consistently.
  **Repaired 2026-11-24 (`0a2f152`); an independent review found no defect.** `_health_failed` (probe raised, or database
  unreachable) decides both exits; a parametrized test covers both states.
- **C3 — `cementic doctor` crashes on a config it accepted.**
  `ExtractionConfig(backends={"epub": "command"})` loads, then `doctor.py:256` →
  `_extraction_commands_check` raises `KeyError: 'epub'` outside any `try`,
  printing a traceback (**executed**). Reproduce:
  `printf '[extraction]\nbackends = { epub = "command" }\n' > bad.toml` then
  `CEMENTIC_CONFIG=bad.toml cementic doctor` → traceback, exit 1. The template has
  the reverse gap (`templates/config.toml`, dispatch in `extract.py`). **Fix:**
  require both tables (`commands`, `command_versions`) at config load whenever a
  backend is `"command"`, naming the file type; fix the template example so it
  dispatches. **Ends when** that config raises at load and the template-derived
  example reaches the command extractor. **Repaired 2026-11-24 (`d219ada`); reviewed, and the review's one nit (the test's regex matched pydantic's input echo) is fixed in `18a5e55`.**
  The validator requires a `commands` entry for every `"command"` backend; the
  pair rule then requires its version. The template's example now selects
  `epub = "command"`, and a test uncomments it and asserts dispatch. The
  `badcmd.toml` repro now exits 1 with a config error and no traceback.
- **C4 — query-string passwords are not masked.** `bootstrap.py:119` and
  `doctor.py:143` render `?password=` and `?sslpassword=` verbatim (authority
  passwords mask); `runner.py` puts bootstrap errors into the log (**executed**
  with synthetic sentinels). Reproduce:
  `make_url("postgresql+psycopg://u:A@h/d?password=B&sslpassword=C").render_as_string(hide_password=True)`
  keeps `B` and `C`. **Fix:** sanitize every site that renders a URL —
  `bootstrap.py:119`, `doctor.py:143`, `runner.py`, config diagnostics — dropping
  or masking credential-bearing query values. Use sentinels only; never print a
  real credential to prove it. **Ends when** both sentinel classes are absent
  from stdout, stderr, JSON and logs, driver failures included.
- **C5 — `status` and `doctor` contradict each other about the daemon.** Live
  2026-11-17 14:11-14:15: `doctor` failed the daemon ("running but not answering
  embeddings", exit 1) and four minutes later `status` reported
  `embedding_healthy: true` beside `llama_daemon: stopped`, with a worker
  `ReadTimeout … read timeout=120.0` and 32 chunks in `processing` (**executed**,
  read-only). Re-checked 2026-11-19 at a fully idle, healthy corpus (pending 0,
  100.0% embedded, no worker error): `embedding_healthy: true` beside
  `llama_daemon: stopped` **still**, which makes it a steady-state reporting
  defect rather than an artefact of the timeout. **Ends when** the two readouts
  cannot disagree without saying why — most likely one field per question: whether
  something answers, and whether it is the one cementic manages.
- **C6 — deferred cleanup can drop a live vector table.** Droppability is
  computed before commit but the drop is unconditional (`collections.py:183-196,224-234`,
  pruning `revisions.py:691-745`, `vector_store.py:332-335`). **Source-traced;
  unexecuted.** First check: isolated PG, retain deletion's cleanup result,
  create and populate another collection on that profile, run the old cleanup,
  assert its vectors survive. **Fix (candidate, not decided):** serialize reuse
  and drop under one per-profile lock and recheck references inside it — a
  recheck alone keeps the race. **Ends when** an interleaving test preserves
  referenced tables and true orphans still go — no broad lock framework first.
- **C7 — the lexical arm can be starved or over-saturated.** `vector_store.py:165-178`
  takes a global unordered `LIMIT` before the scope filter
  (`lexical_candidate_pool=2000`), so another collection or an old revision can
  fill the pool; `probe_documents`/`lexical_should_lead`
  (`search.py:142-145,645-670`) can saturate on one long document and read "rare"
  when it is not (**source-traced**). **Anti-scope:** raising the cap postpones
  starvation, and naively moving the filters can lose GIN access. **Ends when**
  scope retains the intended match with paired recall and
  `EXPLAIN (ANALYZE, BUFFERS)` evidence.

- **C8 — `embedding status` cannot say "not ok".** `cli.py:975-983` exits 0 for
  `stopped` and `ambiguous`, while `doctor` calls the same state `fail` and exits
  1 (`doctor.py:226-244`). Consistent with "status is a query", but a script has
  no way to ask whether the runtime is usable. Source-traced. **Ends when** there
  is an exit-code answer to that question — a flag on the existing command, not a
  new one.
- **C9 — the service story is half-documented and half-wired.** `stop`
  deliberately leaves the embedding daemon running (`cli.py:784-800`) but the
  operations table names only watcher, worker and Postgres
  (`docs/operations.md:25`); `packaging/systemd/cementic@.service:82-84`
  hardcodes `127.0.0.1:11555`, so its wedge check probes nothing whenever
  `daemon_port` differs (the unit's own comment at `:36` admits it, the docs do
  not); and `docs/setup.md:99` says the unit needs
  `llama_cpp.daemon_autostart = true` while the unit header (`:62`) says to set it
  *false* when the server runs under its own unit. Source-traced. **Ends when**
  the docs name what is left running and the unit reads the configured port.
- **C10 — a config error emits an unachievable value alongside a valid one.**
  `config.py:916-930`: `CEMENTIC_LLAMA_N_CTX=8` exits 1 with "Use chunk_size <=
  0, or raise n_ctx", where the 0 is `n_ctx - TASK_PREFIX_TOKEN_ALLOWANCE`
  (`8 - 8`). "raise n_ctx" is the valid half; the `chunk_size <=` half is
  unachievable (`ge=1`, `:450-455`) and only appears when
  `n_ctx <= TASK_PREFIX_TOKEN_ALLOWANCE`. Executed. **Ends when** the message
  suppresses the impossible branch at `n_ctx = 8` and keeps it at a realistic
  one. **Repaired 2026-11-24 (`ee35742`); an independent review found no defect.**

- **C11 — `doctor` reports `ok` while a required check failed.** When the
  extension inspection throws *after* `extension_ok` was computed —
  `_active_extractor_profiles(conn)` at `doctor.py:170-177` — the `except` branch
  replaces `checks["extensions"]` with a `(inspection)` failure while
  `extension_ok` stays `True`, and the verdict at `:263-272` never sees it.
  **Executed 2026-11-18** with the daemon stubbed healthy: `ok=True`,
  `checks["extensions"]["(inspection)"]["status"] == "fail"`, and no top-level
  check carries the failure — so neither the exit code nor a consumer scanning
  top-level statuses can see it. Reproduce with
  `patch.object(doctor, "_daemon_state", return_value=(True, True, None))`,
  `patch.object(doctor, "_active_extractor_profiles", side_effect=RuntimeError)`,
  `patch.object(doctor, "_embedding_server_check", return_value={"status": "ok"})`,
  then `collect_doctor_report(Config())` → `ok=True`. This reproduces the
  2026-11-13 finding that a
  2026-11-17 lane reported as fixed; the lane's *read* lost to the execution.
  **Ends when** the verdict and the exit code both fail for a required failed
  check, counting nested statuses, while intentional warnings still pass.
  **Repaired 2026-11-24 (`2f6f9d1`); the review found a regression, fixed in `24afe1e`, which is pending review.** The regression: a fresh install (Postgres reachable, no cementic tables) failed `doctor`, because `_active_extractor_profiles` alone did not guard a missing table, and its raise became a nested `fail`. It is now guarded, and a test runs `doctor` on a real empty SQLite database. The verdict is now "no check reports `fail` at
  any depth" instead of a conjunction of flags. That exposed a second instance:
  a probe raising after `SELECT 1` printed `database: fail` beside `ok: True`,
  and `TestExtractorDriftCheck::test_a_warning_does_not_fail_the_overall_report`
  passed only through it, because its single mocked row broke the canary and
  lexical probes. That test now stubs both. Residual: such a raise still reads
  "not reachable" for a reachable server; the verdict is now right, the message
  is not.

### Wave D — contracts, docs, packaging, tests

- **D1 — the generated config is not the complete reference.**
  `templates/config.toml` omits `extraction.timeout_seconds`,
  `extraction.memory_limit_mb` and `search.lexical_candidate_pool`, while
  `docs/configuration.md:12-13` and `cli.py:155` call it the source of truth
  (verified field-by-field 2026-11-17; two lanes independently). **Ends when** a
  test parses the template and asserts every `Config` field appears, counting
  commented entries, red first on exactly those three. **Repaired 2026-11-24 (`7737da0`); an independent review found no defect.**
- **D2 — the pooling formula has no oracle.** `embedding_runtime.py:582`; the
  tests at `test_embedding_runtime.py:1647,1664` assert only `is not None` and
  `‖v‖ = 1`, which first-piece, mean and max-pool all satisfy. **Fix:** one
  assertion on the value — inputs `[[3,0],[0,4]]` pool to `[0.6, 0.8]`.
  **Ends when** that assertion pins the pooled value for known inputs.
  **Repaired 2026-11-24 (`5b44cbd`); an independent review found no defect.** The suggested inputs could not do it: mean
  and max pooling both normalise `[[3,0],[0,4]]` to `[0.6, 0.8]`. The test uses
  `[[3,0],[1,2]]` → `(2,1)/√5`, where mean, max, first-piece and
  normalise-then-mean all differ, and fails under a max-pool mutation.
- **D3 — model and runtime identity.** The daemon alias hashes the model *path*,
  not its bytes (`embedding_runtime.py:160-174`; `model_content_digest` is used
  only at `profiles.py:195`), so replacing a GGUF in place reuses the old daemon
  while the profile claims the new bytes; the canary witnesses the server, not
  the digested file (`canary.py:174-206`). Both source-traced and independently
  re-found 2026-11-17. **Fix:** carry the content digest into the runtime
  fingerprint payload so the alias moves with the bytes; keep profile identity as
  is, then re-check the relocation case. **Ends when** a changed model cannot be
  accepted under the previous alias and a relocated identical model still
  resolves.
- **D4 — `stop` takes no lock while `start` does** (`cli.py:797-880` vs `:450`);
  the `clear` path can delete a concurrent `start`'s state files, leaving live
  workers only visible to `ps`. Source-traced. **Fix:** take the same lock
  (`:450`) for the whole read/signal/clear sequence. **Ends when** an interleaving
  test cannot lose a live session's records.
- **D5 — extraction isolation is crash containment only.** The child inherits the
  worker's environment including `CEMENTIC_DB_URL` (`extract.py:527-544`, no
  `env=`), and the timeout kills one PID rather than a process group
  (`:532-545,654-658`). Source-traced, sentinel-probe executed for the
  environment. **Ends when** the child gets a minimal environment and a dedicated
  process group, with cleanup tests.
- **D6 — carried unchanged and unverified from 2026-11-13:** digest-cache
  correctness (`model_digest.py:82-92`), non-object state JSON
  (`state.py:74,121-125`), the index capability registry split
  (`index_strategies.py:54-89`), the duplicate file hasher
  (`source_watcher.py:157-163`), the context-fit probe's identity and
  tail-detection (`scripts/measure_chunk_context_fit.py:62-80,110-127`), "a
  failure prints nothing on stdout" (`docs/operations.md:48-54`), file-limit
  equality as truncation proof (`render.py:371-374`, `status_service.py:593-595`),
  the external-server promise (`docs/configuration.md:72-76`), `docs/setup.md:27`
  ("the repository is private") against README's public URL, "about 2 GB"
  assigned to two different budgets in README and setup, and 3.12 exercised only
  by the unit job.
- **D7 — dependency and CI hygiene.** No unused or undeclared runtime dependency
  was found (re-verified 2026-11-17); dev tools in an extra mean a bare
  `uv sync` removes ruff/mypy/pytest; CI never runs `config init` or
  `init postgres` from the wheel. Keep the pinned extractor versions and the
  typer/click caps and their stated reasons.
- **D8 — a chunk-delete path needs its own PostgreSQL cascade test.**
  `tests/integration/test_revisions_pg.py:601-611` states the reason: SQLite
  enforces no foreign keys unless `PRAGMA foreign_keys=ON` is issued and nothing
  issues it, so the 1503-test non-PG suite cannot see a missing explicit purge.
  One cascade is checked against a real database — the watcher's — and the three
  paths B1-B3 changed have no such test. That is the residual B2 named and the
  only check I would run before the next `cementic start` applies the repair.
  **Ends when** each path that deletes `Chunk` rows asserts on PostgreSQL that
  embeddings and vector rows went with them.
- **D9 (part fixed 2026-11-25): the worker pinned VACUUM's horizon.** Its
  lock connection stayed "idle in transaction" with a snapshot xmin for the
  worker's life (since `6d6e8b8`, 2026-06-30); a manual `VACUUM (ANALYZE)` of
  the five pipeline tables still left 67,516 dead rows in `chunks_v2`, and took
  `status`'s warm collection counts from 2.06-2.40 s to 1.23-1.28 s (executed on
  the live corpus). Fixed in `e7c5cb5` (commit after taking the session lock;
  PG regression reads the holder's state from `pg_stat_activity`), reviewed with
  no defects; on 2026-11-26 the live database showed no open transaction.
  **Autovacuum is not broken** (2026-11-26, `~/.cache/cementic-autovacuum-check.py`):
  the launcher runs and last worked in this database 2026-11-17. Its trigger
  scales with `reltuples` (~2.4M rows, so ~485k dead rows on `chunks_v2` and
  `chunk_embeddings`), not with the reset `n_live_tup` the 2026-11-25 reading
  compared against, so 115,488 dead rows were below it and 0 runs is correct.
  Consequence: on these tables autovacuum runs only after ~20% churn, so
  `chunks_v2` keeps the 67,516 dead rows the pinned horizon left until a manual
  `VACUUM`. A per-table `autovacuum_vacuum_scale_factor` is the lever if dead
  rows ever matter again; not set, since `status` is back to ~1.2 s warm.
- **D9 — index maintenance and recall are unmeasured.** No `VACUUM`, `REINDEX` or
  `ANALYZE` anywhere in `src/`; HNSW tombstones left by churn are never measured
  for recall (`db.py:840-901` builds once, `collections.py:400-420` rebuilds only
  on method change or `--force`); and DiskANN has no filter-aware scan —
  `query_tuning_statements:250-262` sets only `query_rescore` where HNSW gained
  `iterative_scan`, so a selective collection filter on a shared vector table can
  return short lists. Source-traced. **Ends when** a churned index is measured
  against a freshly built one, and the DiskANN shortfall is either measured or
  refused.
- **D10 — the lexical arm's order is arbitrary where `ts_rank` ties.**
  `vector_store.py:160-178` orders by rank with no secondary key; ties are routine for
  short chunks and single-term queries, and fusion is rank-based, so an arbitrary
  tie order becomes the final order and dedup keeps whichever tied chunk came
  first — which becomes the shown `content`. Source-traced. **Settle first:**
  `SELECT count(*), count(DISTINCT rank)` on a few `plainto_tsquery` matches — a
  ratio well below 1 confirms the ties. **Fix:** add a deterministic secondary
  key (document id, then chunk index) so the order is at least reproducible.
  **Must land after the A-wave measurements**, because it changes ranking.
- **D11 — extraction limits and the direct-file path.** The isolated extractor
  allows 3600 s per document (`extract.py:247`), so a hostile file stalls the
  single child for an hour rather than hanging forever; the command extractor
  buffers all of stdout in-process with no rlimit (`:291-293`), and
  `_plaintext_extractor:263-268` reads a whole file with the 512 MiB cap living
  only in the watcher. Source-traced. **Ends when** the cap and the rlimit apply
  wherever a document is read, not only where the watcher read it.
- **D12 — the measurement tools are outside every gate.**
  `scripts/measure_retrieval_quality.py` is 86 KB, and `scripts/check.sh` and CI
  lint and type only `src/` and `tests/` (`ruff check src/ tests/`, `mypy src/`),
  so `ruff` and `mypy` never see the file that produces every retrieval verdict —
  I linted it by hand this session. Its usage lines also say
  `python scripts/…` where `CONTRIBUTING.md` routes everything through `uv run`.
  **Ends when** `scripts/` is in both gates and the usage lines match the
  convention; expect real findings on first run.
- **D13 — five small contracts, each with its evidence.** `__version__`
  (`src/cementic/__init__.py:3`) has zero importers while the CLI reads
  `importlib.metadata` (`cli.py:371`) and nothing ties tag to `pyproject` to
  `__init__`; `pyproject.toml:8-12` omits the 3.13 classifier the CI matrix runs;
  search's `score` mixes cosine similarity with `ts_rank` and is hidden whenever
  the order cannot explain it (`cli.py:1082`), so no `fused_score` field closes
  what `scores_explain_order` documented; `prune_collection_history` records
  artifact paths in `session.info` (`revisions.py:636-656`), which survives the
  `lost_race` rollback (`collections.py:328`), so a second promote in one session
  could unlink live artifacts — latent, because the CLI opens one session per
  invocation; and `EmbeddingProvider` (`embedding_provider.py:14-102`) has exactly
  one concrete implementation, with the duplicate CLI edge-case classes
  (`tests/unit/test_cli.py:2090,2179,2341`) as the standing deletion candidates. All
  source-traced. **Ends when** each is fixed or explicitly accepted.

### Checked on 2026-11-17 and not a defect

Recorded so nobody re-runs them:

- **The live corpus's 392 done-chunkings-owning-zero-chunks is correct.** All 392
  are sources the user deleted (`status='deleted'`; zero of the files exist;
  `deleted sources that still own chunks: 0`). `doctor`'s predicate
  (`doctor.py:690-700`) excludes them by design and reports `ok`.
  **Corrected 2026-11-18: the predicate does catch a live-source stranding of
  B1's shape** — run against that seeded state its own SQL returns 1, and 0 for
  the deleted twin. An earlier line here claimed the opposite; the check refuted
  it. What it cannot see is a stranding whose hash no longer matches the
  extraction, which is the state the *old* failure-path bug left and B2/B3 close.
- **DiskANN `num_neighbors > search_list_size` is not a config-validation defect.**
  pgvectorscale accepted both orders on a scratch database (executed).
- **`config` cross-field validation is not sound.** The `epub=command`
  combination loads and then crashes `doctor` (C3); a 2026-11-17 lane reported
  this area clear and the check refuted it.
- **Doctor's `ok` gate does not hold — C11.** An earlier note in this section
  said it did, on a lane's reading of `doctor.py:263-272`. The check refuted it:
  a required check failing *nested* one level deeper leaves `ok=True` and the
  exit code 0.
- **No `shell=True` in extraction.** All three `subprocess` calls take argv
  lists, and `{path}` is substituted per element, so no word-splitting or quoting
  injection.
- **No 3.13-only syntax under the 3.12 floor.** No `typing.TypeIs`, no PEP 696
  `TypeVar` defaults, no `Path.full_match` — so `requires-python >=3.12` matches
  the syntax used.
- **The file lock behaves.** Contention blocks, a SIGKILLed holder releases
  immediately, and fds are non-inheritable, so a stale lock cannot wedge and a
  daemon's children cannot pin one.
- **`config show` masks both secret fields**, and the CLI prints no URL or
  password for an invalid `CEMENTIC_DB_URL` (the *query-string* hole is C4, a
  different site).
- **The PG CI job cannot silently skip.** It asserts `skipped == 0` from the
  junit XML and auto-marks tests by fixture, so a pg test that loses its marker
  fails the job rather than quietly not running.

### Not yet verified, and the grades that depend on it

Why some items stop at `source-traced`, and why B1-B3 are not yet a production
claim. Each is a limit on the evidence above, not a finding:

1. **PostgreSQL-semantics anything.** The three pipeline repairs were proven on
   SQLite, which enforces no foreign keys — that is D8. Run the `-m pg` suite and
   add the cascade tests before applying the repairs to a live corpus.
2. **No retrieval number was re-measured.** Neither audit pass started the
   embedding server; A2's table comes from arms cached 2026-09-23, so it
   describes that snapshot, not `HEAD`.
3. **The live corpus was read, never written.** Queries only: 24,533 documents,
   2,423,430 chunks, 26 GB, one active revision, all embeddings `done`.
4. **Corpus-scale throughput, multi-collection latency, and the ANN recall in
   D9 were not measured.**
5. **A fresh-install path was not exercised** (no wheel build + install +
   `init postgres` from the wheel; CI does not run that either — D7).
6. **No service was started or restarted, and no production database row was
   written.**

### Closure rules

Write the failing regression first, then the smallest correction, then have a
reader who did not write it check the change; a probe log showing wrong
behaviour is not a passing regression. Update the item in place with its grade;
do not add a second order. PG fixtures may create and drop `*_test` databases —
never point them at the live corpus. Worker and runtime repairs additionally need
an approved tiny-corpus supervised CLI→daemon→index→promote→search run before any
production claim. Do not restart the live service, change persisted profile
identity under an active import, or re-embed without authorization.

**A "checked and clear" verdict carries the same grade as a finding.** All three
corrections the 2026-11-18 second pass made came from one error: a lane's *read*
was accepted as clearing an item the 2026-11-13 audit had *executed*. Clearing a
recorded finding therefore needs the same instrument that raised it — re-run it,
or keep it open. `checked, not reproduced` is a result; `checked, looks fine` is
not.

## Closed execution record (2026-10-22)

**CLOSED as an execution schedule; historical outcomes and explicitly parked
risks remain below.** The former handoff recorded completion of the October
waves and release. It is not a second live plan; follow "Execution order — open
items" above for new work. This record merged the October audit, CLI-surface
work, and retrieval Phase 2. Its line numbers refer to `73b5d4c`, not current
source. The audit note has since been rewritten; the old local report is
preserved at `~/.cache/cementic-audit/review-codebase-before.html`.

**Ordering is load-bearing:**
- **Correctness comes first, and the search projection fix comes first within it.**
  It is a one-line fix for a defect every multi-hit search shows.
- **Worker changes land before the Phase 2 rebuild.** These are the attempt cap,
  the `last_error` clear, rename as re-path, the schema retrofits, set-based
  embed write-back, and extraction isolation. The rebuild re-extracts all 23k
  PDFs, which is when a poison PDF is likeliest to surface, and set-based
  write-back shortens it.
- **Worker changes need a quiet moment.** The unit runs the working tree, so
  each one takes effect at `systemctl --user restart cementic@papers`. Restart
  only while nothing is mid-batch.
- **The import diet precedes `cementic run`**, and `cementic run` precedes the
  systemd copy. This is the CLI audit's own constraint, plus the packaging step
  that now depends on it.
- **The lexical-arm change waits until 2a closes**, so the model comparison is
  never scored across two search behaviours.
- **The schema retrofits go in one step**, because `create_all` never alters an
  existing table. The attempt cap adds the first retrofit, and the efficiency
  step adds the rest through the same helper.
- **The functional-core refactors are behaviour-preserving, one commit each.**
  The embed planner lands before the rebuild. The rest can land any time after
  correctness.
- **The release comes last.** It waits for everything, the rebuild included
  if the riders pass (decision log, 2026-10-23).
- **Rider code stays out of the live pipeline until the rebuild is
  authorized.** Wiring 2b, 2c or 2e into extraction or chunking re-versions the
  profile, and the next restart of `cementic@papers` would start the 108 h
  rebuild by itself. Until the verdict, the riders exist as pure functions the
  harness calls.

### Waves (2026-10-23)

The open items below, grouped so each wave's members edit disjoint functions
and run concurrently. Each member works on its own `claude/` branch in a
worktree under `$TMPDIR` (handoff → environment quirks), lands on one wave
branch, and the user runs `./scripts/check.sh` before the next wave starts.
Test files are shared; their hunks touch different tests.

**Wave A — five members, concurrent.**
- *CLI output contracts* (`cli_collection.py`, the `embedding status` and
  `chunk` commands in `cli.py`, `embedding_runtime.py`, `vector_store.py`,
  `search.py`), one member, in this order: "Machine-readable output for the
  three query commands" → "Rename the filter's chunk index key" → "A document id
  in search results".
- *Watcher* (`source_watcher.py`, `db.py`, `revisions.py:303`), one member:
  "Functional core" 3 (watcher identity choice) → "Schema retrofits and
  efficiency" 1 (one retrofit pass) → 2 (restart without re-hashing). Identity
  goes first because 2 edits the same function.
- *Extraction isolation* (`extract.py`, the extract step of
  `pipeline_worker.py`). The 200-PDF byte-identity and wall-clock numbers run
  in the user's terminal on an idle machine; the member hands over the command.
- *Embed planner* ("Functional core" 1; `_step_embed` in
  `pipeline_worker.py`).
- *Small cores* (`revisions.py`, `collections.py`, `config.py`, `stop` in
  `cli.py`): "Functional core" 4, 6 and 2, and "Schema retrofits and
  efficiency" 4, one commit each.

**Wave R — the measurements, concurrent with Wave A.** Harness work only
(`scripts/measure_retrieval_quality.py`, new pure functions); nothing reaches
the live pipeline. "Rider measurement" and "Fuzzy matching" under "Retrieval
Phase 2". The scoring runs go to the user's terminal.

**Wave B — after Wave A's gate.**
- *`cementic run`*, then the systemd copy and the shared-machine warning
  ("Packaging, docs and deletions").
- *Lexical arm* ("Retrieval"), after "A document id in search results", since
  both edit `search.py` and `vector_store.py`.
- *One table printer* ("Functional core" 8).

**Wave B — DONE 2026-10-23**, gate passed (`claude/wave-b`); results under
"Lexical arm" and the systemd copy below.

**Typo fallback — DONE 2026-10-23**, gate passed (`claude/typo-fallback`);
result under "Fuzzy matching". "Fuzzy matching" chose relaxed
OR as a fallback for an empty lexical arm; implement it in `search.py` and
`vector_store.py`. It goes before Wave C because that wave renames across
every module.

**Wave C — DONE 2026-10-23**, gate passed (`claude/wave-c`): `check.sh` with
pg, a service restart, `status` and `doctor` all exit 0. "Functional core" 7,
public names.

**Wave D — the rebuild, if the riders pass. EMPTY (2026-10-23):** the riders
failed their rule ("Rider measurement"), so there is no rebuild, and "Schema
retrofits and efficiency" 3 waits for the next one.

**Then "Release 0.3.0".**

### Correctness

**1. Search shows each document's best chunk.** **DONE, on main since 2026-10-23 (`b756181`).** `_merge_arms` (`search.py:479-491`)
fills `by_path` last-write-wins over score-ordered rows, so a multi-chunk paper
carries its *worst* vector chunk while ranked by its best, and
`scores_explain_order` then hides the score column. Use first-write-wins, key on
`(collection, source_path)`, and lift the merge into a module function taking
`lead` as a parameter so it is testable without a session.
*Ends when:* a unit test with rows A 0.9, B 0.8, A 0.3 returns A's 0.9 chunk; it
fails on `73b5d4c`; harness `score` numbers are unchanged, since ranking does
not move.
*Anti-scope:* no ranking change, no `document_id` yet (the CLI step "A document
id in search results" re-keys on it later).

**2. Attempt cap for work that kills the worker.** **DONE, on main since 2026-10-23 (`350aeca`).** The pg retrofit test has not run; the crash loop is tested on SQLite. Today a document whose
extraction segfaults MuPDF or OOM-kills the worker is re-claimed first on every
restart, because the claim orders by lowest id and `requeue_interrupted_artifacts`
(`revisions.py:364-420`) resets every `processing` row. Add `attempts` to
`extracted_documents` and `chunked_documents`, bump it in the claim commit, and
have requeue stamp rows at the cap `failed` with a reason naming the count. The
schema change is an `ADD COLUMN IF NOT EXISTS ... DEFAULT 0` retrofit in
`create_tables`, beside the existing ones.
*Ends when:* a pg test drives claim → simulated death → requeue to the cap and
the next document is claimed; `status --verbose` shows the reason.
*Anti-scope:* no timeout here, since hangs are the isolation step's job; leave
embeddings alone, because an embed crash is the server's, not the worker's.

**3. Tokenizer offline.** **DONE, on main since 2026-10-23 (`696dd55`).** Proven here: cold and blocked. Not provable in the sandbox: warm and blocked. tiktoken caches `cl100k_base` in
`$TMPDIR/data-gym-cache`, which is wiped at reboot, and re-downloads it on
first use. Offline, `cementic chunk` prints a 26 KB traceback, the worker
stamps chunks failed, and 57 tests fail. Route the three `get_encoding` sites
(`chunk.py:87`, `search.py:79`, `embedding_runtime.py:425`) through one helper
that defaults `TIKTOKEN_CACHE_DIR` to the cementic data dir unless the user set
it. Add a `doctor` check for the cached encoding, and make `chunk` print one line
on a fetch failure. The decision log says why this beats vendoring or
server-side counting.
*Ends when:* with the cache warm and the network blocked, `chunk` works; cold
and blocked, `chunk` exits 1 in one line and `doctor` names the fix.

**4. A rename re-paths instead of re-embedding.** **DONE, on main since 2026-10-23 (`655f4c7`, `1974aa6`).** The directory case uses watchdog's synthesised per-file events, not a live observer. `on_moved`
(`source_watcher.py:439-449`) runs delete-then-create, and the delete purges
vectors at once. When the destination is unregistered and the source row is
live, update `source_path` in place: the same outcome
`_document_reached_by_another_path` already gives a moved tree found at scan.
*Ends when:* an integration test moves a file and a directory under a live
watcher and the chunk ids survive with no re-embed.
*Anti-scope:* do not defer deletes in general. The sync-client
delete-then-create trade at `source_watcher.py:285-298` is documented and
separate.

**5. Clear `last_error` after any productive pass.** **DONE, on main since 2026-10-23 (`fde1f1c`).** The clear at
`pipeline_worker.py:598-600` runs only on an idle pass, so a 10-second server
blip stays red in `status` for a whole import.
*Ends when:* a unit test of error, then productive pass, sees it cleared.

**6. Drop `verbose` from the runtime fingerprint.** **DONE, on main since 2026-10-23 (`fe6d057`).** It reverses a 2026-08-23
line, and the reason is in the decision log. It stays in the launch command.
*Ends when:* two configs differing only in `verbose` fingerprint equally. Expect
one daemon restart on deploy, because the alias changes once.

**7. Two CLI lies.** **DONE, on main since 2026-10-23 (`3fd2dd7`).** The `search` synopsis shows `[TRAILING_COLLECTIONS]...`,
which only works after `-c` (`cli.py:387-402`). Make usage and help show the
working form, `search "q" -c a b`, which the `tool-cementic` skill uses.
`config init` always writes the user-dir path (`cli.py:166`). Write the path
`config path` resolves to, or refuse and name the file that shadows it.
*Ends when:* `--help` shows only accepted forms, and `config init` with
`./cementic.toml` present does not write a file nothing reads.

**8. The small ones, one commit.** **DONE, on main since 2026-10-23 (`ebb2672`).** Usage errors exit 2 through `typer.Exit(2)`, not `BadParameter`, which would have changed every message's wording.
- The extractor profile display name exceeds `String(100)` with about eight
  backends (`profiles.py:250-255`), so truncate it, since the fingerprint
  carries identity.
- Plaintext extraction rejects non-UTF-8 files (`extract.py:239`), so decode with
  replacement. Only files that fail today change output.
- cementic's own argument errors exit 1 where Click's exit 2 (`cli_shared.py:431-441`),
  so raise `BadParameter`.
- `doctor` prints an empty `extensions:` heading and raw driver text when the
  database is down, so reuse the one-line unreachable message the other
  commands print.
*Ends when:* each has a test, and `check.sh` is green.

### User-facing CLI

The CLI-surface audit's remaining steps, carried over verbatim from 2026-09-10
except for renamed headings. Its rationale, and the directions it closed, are
under "Decided — the CLI surface after the `llm` audit". **Ordering:** the
import diet precedes `cementic run`, because `cli.py` does not import
`source_watcher` and `cementic run` adds a path to it. Done naively, `cementic run`
undoes the import diet. Machine-readable output precedes the document id,
because both change output contracts and the convention is fixed in the first.
The key rename is independent. Then four audit additions.

#### Import diet — stop the CLI importing the database and HTTP layers

**DONE, on main since 2026-10-23 (`1b5d7f6`..`b6a6632`); the user's gate,
including pg, passed.** `import cementic.cli` loads none of the six guarded modules
(`test_cli_import_does_not_pull_in_the_database_or_http_layers`). Interleaved,
best of 10, measured under load average ~20 so absolute numbers run high:
`import cementic.cli` 477 ms median against 1060 ms on `791c406`, `cementic
--version` 502 ms against 1264 ms. An independent review found no behaviour
change across 26 `status` scenarios diffed against `791c406`. The pg tests
whose patches were repointed (`test_cli_pg.py:114,134`,
`test_pipeline_worker.py:660,681`) passed in the user's gate.

The measured defect. Import time for `cementic.cli`, and for the set a light
command actually needs, six runs each (import only, excluding interpreter
startup). **Measure on an idle machine**: the first numbers taken for this plan
were recorded while `check.sh` was running and were about 2× too high, which is
corrected here.

| | idle | under a concurrent test run |
| --- | --- | --- |
| `import cementic.cli` today | 375–456 ms | 893–1079 ms |
| light floor (typer, rich, pydantic-settings, the leaf cementic modules) | 146–177 ms | 365–388 ms |

The light floor was verified to have `sqlalchemy` and `requests` absent from
`sys.modules`. The stable figure is the **ratio, about 2.5×**; the absolute
saving is roughly 230 ms idle and roughly 600 ms on a busy machine, on every
invocation of `--version`, `config path`, `extract` and `chunk`, none of which
touch a database. For scale, `cementic --version` end to end is 0.50–0.68 s
idle, so this is most of what that command spends.

**Refined 2026-10-23 against `791c406`.** Re-probed: all six guarded modules
are still in `sys.modules` after `import cementic.cli`. The counts below
replace the 2026-09-10 ones, which undercounted the test cost about 45×.

**What changes: 18 heavy module-level import statements move inside the
functions that use them**: `config.py` 2, `render.py` 3 (1 after the status document split), `cli_shared.py` 3,
`cli_collection.py` 2, `cli.py` 8. "Heavy" means importing the module alone
loads `sqlalchemy`, `requests` or `tiktoken`, probed per module; `supervisor`,
`state`, `hybrid`, `filelock`, `validation`, `cli_format`, `embedding_text` and
`index_strategies` are light and stay. `extract` and `chunk` are heavy only
through `config.py`, so fixing `config.py` also lightens `cementic extract` and
`cementic chunk` — but `chunk` still loads `tiktoken`, so `cli.py`'s
`chunk_text` and `TokenizerUnavailableError` imports move too. Two of those are
the crux: `config.py:27`
(`from sqlalchemy.engine import URL, make_url`) and `config.py:30`
(`from cementic.vector_store import HNSW_ITERATIVE_SCAN_MODES`). Verified
2026-09-10: `import cementic.config` alone pulls SQLAlchemy, and every light
command reaches `_get_config` or `resolve_config_path`, so **leaving `config.py`
alone caps the payoff at about 250 ms and fails the new guard test.** It is
all-or-nothing per dependency: one surviving edge re-imports the whole layer.

Three edges are not plain moves, each decided 2026-10-23:
- `render.py:25`'s `DaemonHealth` is a runtime enum comparison at
  `render.py:106`, so a `TYPE_CHECKING` guard does not work; it gets a real
  function-local import.
- `search.MAX_SEARCH_RESULTS` is consumed at `cli.py:977` inside a
  `typer.Option(max=…)` default, evaluated at import time. **Inline `max=50`**
  and add a test pinning it equal to `search.MAX_SEARCH_RESULTS`; no new
  module.
- `HNSW_ITERATIVE_SCAN_MODES` is read by the `hnsw_iterative_scan` validator
  (`config.py:814`), which runs whenever a config sets that field, so a
  function-local import there would load SQLAlchemy on every command for those
  users. **Relocate the tuple to `index_strategies.py`**, already a light module
  `config.py` imports; `vector_store.py` imports it from there.

**Hidden cost, and the largest one in this plan: 225 patch sites, 30 names,
5 test files.** Tests patch names bound by these imports at the importing
module (`cementic.cli_shared.get_engine` 42, `get_session_factory` 34,
`cementic.cli.Searcher` 17, `check_health` 17, ...). Moving an import into a
function deletes that module attribute and `unittest.mock.patch` raises
`AttributeError`. **Repoint each to its source module** (`cementic.db.get_engine`);
the function-local import reads the patched attribute at call time. Decided
2026-10-23 over thin wrapper seams, which would keep ~30 production functions
whose only reason is the tests.

**Patches cannot be repointed ahead of the import move.** While `cli.py` still
does `from cementic.search import Searcher` at module level, it holds its own
binding, so patching `cementic.search.Searcher` does not reach it. Each import
move and its repoints land together.

**Commits, one per file, each green, in two parallel waves.** Each runs on its
own branch and worktree off `claude/import-diet`, and merges back. The waves are
cut along the source files each commit edits; the test files are shared, but
their repoint hunks touch different patch strings.
- **Wave 1, concurrent:** `config.py` (with the `index_strategies`
  relocation); "Functional core" step 5, the status document split (edits
  `render.py`, `status_service.py` and the two `cli.py` call sites);
  `cli_shared.py`; `cli_collection.py`.
- **Wave 2, after the split merges, concurrent:** `render.py` (`DaemonHealth`
  only); `cli.py` (with the `max=50` pin). `cli.py` waits because the split
  edits its status call sites.
- **Last:** the guard test below, which can only pass once both waves are in.

**Why the split goes first (2026-10-23):** `render.py`'s heavy imports exist
because it runs queries, which breaks functional core / imperative shell.
Deferring them would hide the dependency; the split removes it. After the
split, `render.py`'s diet commit moves only `DaemonHealth`. Without it,
`render.py` would be edited twice, once to defer the imports and once to delete
them.

*Exit condition:* a new structural guard beside the existing PDF one, asserting
that after `import cementic.cli` in a subprocess, none of `sqlalchemy`,
`requests`, `tiktoken`, `cementic.pipeline_worker`, `cementic.collections` or
`cementic.db` is in `sys.modules`. Structural, not clocked, so it does not flake
under machine load. Probe for `sqlalchemy`, not `sqlalchemy.orm`: the cost is in
`sqlalchemy/__init__.py`. Naming the cementic modules too makes a regression
point at the module that reintroduced it. Plus `./scripts/check.sh` green,
including the seven other budgets in `test_cli_performance.py`.

*Anti-scope:* move imports, relocate the one tuple, and repoint the patch targets. Do not restructure
the module graph, do not defer `pydantic_settings` or `importlib.resources`
(that is the next ~400 ms and a separate, larger change), and do not make
`cli_collection` lazily loaded — `collection_app` is bound at `cli.py:79`, and
deferring it needs a lazy Typer group.

*Risk:* `config.py` already carries four function-local imports to dodge cycles
with `embedding_runtime` and `extract`. Moving an import *into* a function
cannot create a cycle, only break one, so the hazard is exposure rather than
creation. `index_strategies.py` has no cementic imports, so relocating
`HNSW_ITERATIVE_SCAN_MODES` there does not reshuffle the knot.

#### Machine-readable output for the three query commands

`collection list`, `collection revisions`, `embedding status`. Skip `stop`: it
is an action, not a query.

**`collection list` is not made redundant by `status --json`, despite the
overlap.** Verified 2026-09-10: `status --json` already emits a `collections`
block carrying documents and the active, ready and building labels, a strict
superset of what `collection list` prints. It costs more, because it also probes
workers and the daemon:

Measured idle, after the 2026-09-10 vacuum described below:

| | range |
| --- | --- |
| `cementic status --json` | 1.37–1.95 s |
| `cementic collection list` | 0.65–0.96 s |

So the cheap path earns its place, though by about 2× rather than the 3× an
earlier measurement suggested. That earlier pair (4.4–6.2 s against 1.6–1.8 s)
was taken while `check.sh` ran *and* before the vacuum, and is superseded.

**The `status` regression this step first surfaced is fixed.** It was planner
statistics: `chunks_v2` and `chunk_embeddings` were last analyzed 2026-08-24,
before the corpus doubled and before the 2026-09-09 repair. `VACUUM (ANALYZE)`
on 2026-09-10 took `load_pipeline_status_bulk` from 2.8–2.9 s to 0.62 s and
`status` end to end from ~4.1 s to ~1.6 s. Details and the operational lesson
are in `TODO.md`'s `cementic status` entry.

*What changes.* `collection list --json` emits JSONL from `CollectionSummary`
(`collections.py:52`), one object per collection, with `ready_revision_label`
and `building_revision_label` as **separate keys**. Do not reuse
`render._in_flight_revision_text` (`render.py:181`): it collapses the two into
one string and embeds rich markup. `collection revisions --json` emits JSONL
built from the `PipelineRevision` ORM rows, and must be built **inside** the
open session, because the profile relationships lazy-load; it can expose the
full fingerprints the table truncates to eight characters. `embedding status
--json` emits one document with the atoms latent in today's string:
`state` in `running`/`stopped`/`ambiguous`, `pid`, and `recovered`.

*Anti-scope, and it matters.* `embedding status` performs **no health probe**
today — `llama_daemon_status` (`embedding_runtime.py:1055`) returns a string
built from a pid and a recovered-flag. Do not add `probe_daemon` to it: that
changes the command's cost and meaning, and `status`/`doctor` already own the
health question. Add a structured helper alongside `llama_daemon_status` rather
than changing its return type — four tests
(`tests/unit/test_cli.py:1825–1864`) pin the literal string `"stopped"`.

*Exit condition:* each of the three commands' `--json` output parses under `jq`,
and `test_database_hint_is_one_unwrapped_stderr_line`
(`tests/unit/test_cli.py:2533`) still passes — it asserts stdout is empty when
`collection list` fails, and a `--json` error path must not break that stream
purity.

*Convention to settle here, once:* a command returning a list emits JSONL with a
bare `json.dumps` per line, as `search` does (`cli.py:1004`); a command returning
one object emits `json.dumps(doc, indent=2, default=str)`, as `status` does
(`render.py:393`). `doctor` uses `sort_keys=True` instead; leave it alone rather
than churn a third command to match.

#### `cementic run` — promote the runner subcommands

`cementic.runner` already has both commands with foreground semantics and a
deliberate non-zero exit on fatal startup (`runner.py:93, 141`), specifically so
a service manager can see it. This is surfacing existing code.

*What changes.* Expose them as a `cementic run watcher` / `cementic run worker`
group, then point the packaged unit at it (2026-10-22: the five old units are
replaced by a copy of the live one, under "Packaging, docs and deletions"). A group rather than two top-level commands,
because the surface is already the audit's weakest point and this adds one entry
rather than two.

*Risk, and the reason for the ordering.* `cli.py` does not import
`source_watcher` today. Mounting the runner eagerly would pull it in and undo
the import diet, so the group must load its implementation inside the command body.

*Anti-scope:* do not change what the workers do, do not add a `--foreground`
flag to `start`, and do not make `start` spawn the new commands — the supervisor
matches processes by command line (`supervisor.find_pids_by_cmdline`), so
changing the spawn string is a separate change with its own failure mode. Leave
the user's own `~/dotfiles` unit for last, and keep it pointing at the
checkout's interpreter: that pins the PyMuPDF version in the extractor
fingerprint, and switching to the installed snapshot re-versions the corpus.

*Exit condition:* `cementic run worker --collection papers` starts and stops
cleanly in the foreground, the packaged units start under `systemctl --user`,
and the import-diet guard test still passes.

#### Rename the filter's chunk index key

One line at `cli.py:1155`, from `{"index": …}` to `{"chunk_index": …}`, plus the
six test sites asserting or feeding the key (`tests/unit/test_cli.py:481, 2687,
2712, 2718, 2795, 2806` — two of those are `chunk` stdin fixtures, not
assertions, so a grep for the assertion alone under-counts the work) and the
README pipe example. A breaking change to an output format with no known
consumers, which is why it only gets more expensive to defer.

*Anti-scope:* the key name only. Do not add document identity to the filter and
do not make it drop whitespace chunks to match the worker — those divergences
are documented under "Pipeline as composable filters" and are the honest
description of a debugging tool.

*Exit condition:* `cementic extract X | cementic chunk | cementic embed` still
runs end to end, and no test or doc still says `index`.

#### A document id in search results

*What changes, and it is a query change rather than a dict change.* Neither
`vector_store.knn_sql` (`vector_store.py:147`) nor `lexical_sql`
(`vector_store.py:182`) projects an id today. Both already join
`source_documents`, so this is adding `sd.id AS document_id` to two SELECT
lists, two constructor edits in `search.py` (:337 and :380), one key on the
`SearchResult` TypedDict (`search.py:80`), and the README field list.

*Decided: `document_id` only, not `chunk_id`.* `_merge_arms` dedupes by
`source_path` and lets the vector arm win the projection (`search.py:407–412`),
so a chunk id would be whichever chunk the winning arm happened to match —
arbitrary, and unstable across a query the other arm leads. A document id is
stable because path and document are one-to-one. *Added 2026-10-22:* once the
id exists, re-key the search projection (Correctness step 1) on it instead of
`(collection, source_path)`.

*Exit condition:* `cementic search Q -c papers --json | jq -r .document_id`
returns ids, and the README field count matches the emitted keys — the defect
the 2026-09-10 docs fix corrected was exactly that count drifting.

*Anti-scope:* one id field. Not the artifact path, not the chunk index, not the
revision label; each is a separate argument about what a result is for.

*Anti-scope for the CLI steps, so nobody re-derives it:* no ingest command
for embedded JSONL and no search-by-vector (the composability decision above
says why — and note it does not reach `cementic add`); no deletion of
`start`/`stop` or the supervisor; no dropping of PostgreSQL or the daemon to
match `llm`'s zero-dependency shape, which is the engine and not the interface;
and no unifying of the `--force` short forms.

#### Audit additions

- **Drop `search --limit`.** **DONE, on main since 2026-10-23 (`239e565`).** It is a third spelling of `-n` and clashes with
  `status --limit` (`cli.py:966`). *Ends when:* `search --limit` is a usage
  error, and no doc or test names it.
- **README lists the filters.** **DONE, on main since 2026-10-23 (`239e565`).** `extract`, `chunk` and `embed` are the only way
  to test an extractor without a database. *Ends when:* README's command block
  names them.
- **Document the JSON shapes.** **DONE, on main since 2026-10-23 (`239e565`).** Cover `status --json` and `doctor --json` in
  `docs/operations.md`, including the `error` key and which keys vanish when the
  database is down (`render.py:355-386`). Do it alongside the JSONL convention
  above. *Ends when:* the documented keys match a test that asserts them.
- **Delete `collection_callback`** **DONE, on main since 2026-10-23 (`a4eeb5b`).** (`cli_collection.py:33-38`). It never runs,
  because `no_args_is_help` fires first, and its unit test calls it directly.
  *Ends when:* the function and that test are gone and `cementic collection`
  still prints help.

`collection list` stays a separate command. The decision log has the
reaffirmation.

### Schema retrofits and efficiency

**1. One retrofit pass.** Use the helper the attempt cap introduced, in
`create_tables`:
- add `size_bytes` and `mtime_ns` to `source_documents`;
- drop the two redundant prefix indexes, `ix_source_documents_collection`
  (`db.py:71`) and `ix_chunk_embeddings_profile_status` (`db.py:307`). Both have
  been deferred since 2026-08-26;
- set `NOT NULL` on the three `chunk_embeddings` scope columns, which stayed
  nullable from a deleted migration. Refuse with a count if any NULL row exists.
Fix the stale index credit at `revisions.py:303`.
*Ends when:* a pg test builds the old shape, runs `create_tables`, and matches a
fresh database. `EXPLAIN` of the embed claim and of
`_document_reached_by_another_path` still uses the wider indexes.

**2. Watcher restart without re-hashing.** Every start SHA-256s the whole
corpus (`source_watcher.py:897-901`). Compare `(size_bytes, mtime_ns)` first,
and hash only on change.
*Ends when:* a test counts zero hashes on an unchanged second start, and the
`papers` watcher restart time is recorded here, before and after.
**DONE 2026-10-23 (Wave A).** `systemctl --user restart cementic@papers` to
"scan complete": 683 s on the old code, 219 s on the second start of the new
one (the first, 630 s, fills the new stat columns and hashes once). Item 1's
`EXPLAIN`: the embed claim uses `ix_chunk_embeddings_claim`, the move lookup
`ix_source_documents_collection_file_hash`. Logs:
`~/.cache/cementic-waves/watcher_restart_*.log`, `explain_indexes.log`.

**3. Measure the extract and chunk claims.** They order by id over outer-joined
`IS DISTINCT FROM` predicates (`pipeline_worker.py:641-669, 807-835`), which
likely walks the done prefix. The embed claim had this exact pattern, measured
and fixed. Run `EXPLAIN (ANALYZE, BUFFERS)` at a mostly-done revision. The
Phase 2 rebuild at about 90% is the natural moment.
*Ends when:* the plan is recorded here with a fix, or a verdict of "flat in the
done count".

**4. `collection remove` by subselect.** `collections.py:143-175` loads every
document as an ORM object and ships three literal `IN` lists.
*Ends when:* a pg test passes and the statements carry no id literals.

*Anti-scope:* no TOML parse cache, for the reason under "Deliberately not
done", and no throttling of the worker's state-file writes.

### Functional core

Behaviour-preserving, one commit each. A commit that has to change an existing
test has changed behaviour and is out of scope. *Anti-scope for the phase:* no
new layers (no state-machine framework, no command bus), and no module-graph
change beyond the one split named below.

1. **Embed planner and set-based write-back, before the rebuild.**
   `_step_embed` (`pipeline_worker.py:963-1170`, about 210 lines) mixes the
   claim, publishing, retry policy, provider calls and write-back. Extract a
   pure `plan_embed_outcome(claimed, results, errors)` that returns done,
   failed-with-reason and release sets. Write back with two set UPDATEs in place
   of about 96 statements per 32-chunk batch, and drop chunk ids that vanished
   mid-request before the vector upsert, which closes the foreign-key race at
   `:1134-1168`.
   *Ends when:* the outcome policy is tested as data, the statement count per
   batch is measured, and the pg suite is green.
2. **`stop` decides as data.** **DONE, on main since 2026-10-23 (`b4e1bed`).** `stop_background` (`cli.py:751-897`) picks one of
   nine messages inline with `os.kill`. Make the decision a pure function of
   processes, liveness and kill results, returning messages, the next state and
   the exit code.
   *Ends when:* each of the nine branches is a table-driven test.
3. **Watcher identity choice.** **DONE, on main since 2026-10-23 (`745a2aa`).** Inside `_register_document`
   (`source_watcher.py:865-966`), "which existing row is this file" becomes a
   pure function over the three lookups. *Ends when:* tested without a session.
4. **Target-revision rule.** **DONE, on main since 2026-10-23 (`1be44a2`).** The resurrect, supersede or create decision in
   `get_target_revision` (`revisions.py:222-279`) becomes a pure function over
   existing revisions and profile ids. *Ends when:* tested without a session.
5. **Status document split.** **DONE, on main since 2026-10-23 (`4989219`).** **Pulled forward into the import diet
   (2026-10-23, user's call): it runs before the diet's `render.py` commit.**
   `render.build_status_document` becomes a query function in `status_service`
   and a pure document builder, dropping the two smuggled callables and the
   hint parameter. `_print_collection_detail` stops loading file progress
   mid-print (`render.py:259`); its caller loads `files` and passes them in.
   *Ends when:* the builder is tested from plain data, and `render.py` imports
   nothing from `collections` or `status_service`. Exception to the phase's
   no-test-changes rule: `tests/unit/test_json_shapes.py` imports
   `build_status_document` and passes the callables this step drops, so it is
   rewritten to the new signature. The JSON shapes it asserts must not change.
6. **`Config` as a value.** **DONE, on main since 2026-10-23 (`98784e3`).** Move the path defaulting out of `Config.__init__`
   (`config.py:1160-1191`) into an after-validator. Split the diagnostics half
   (`config.py:129-412`) into `config_diagnostics.py`, the one module-graph
   change this phase allows. *Ends when:* two `Config()` built from different
   working directories differ only in the fields that name a path.
7. **Public names for cross-module use.** Drop the underscore from the five
   `render._print_*` helpers, the 17 `cli_shared` names `cli.py` imports, and
   `_TASK_PREFIX_TOKEN_ALLOWANCE`. Fix the "pure bookkeeping" label on
   `_over_budget_reasons`, which may make an HTTP call. Capture
   `extracted.content_hash` into a local in `_step_chunk`, not off a detached
   instance. *Ends when:* no `_`-prefixed name is imported across modules.
   **DONE 2026-10-23** (`a97a0ff`, `3d22027`): an AST scan of `src/` finds no
   `_`-prefixed name imported or attribute-read across modules.
   `_get_config` became `cli_config` and `_load_supervisor_state`
   `read_supervisor_state`, since `config` and `supervisor` export the bare
   names.
8. **One table printer.** Replace the three hand-rolled column-width printers
   (`cli.py:674-691`, `cli_collection.py:114-123`, `:329-339`) with a single
   pure rows-to-lines helper. *Ends when:* the CLI tests are unchanged and the
   helper has its own tests.

### Extraction isolation, before the rebuild

Extract PDFs in a child process with a wall-clock timeout and `RLIMIT_AS`. A
crash or timeout stamps the document failed with the reason. Today MuPDF parses
in the worker, which holds the database credentials, with no limit, and the
900 s timeout covers only command extractors.
*Pre-registered:* on a 200-PDF sample, the extracted text must be byte-identical
to in-process extraction, so the extractor fingerprint must not move.
Extraction wall clock may rise at most 5%. Past that, use one long-lived child
restarted on death instead of one process per document.
*Ends when:* both numbers are recorded here, and a test PDF that kills its
child is stamped failed while the next document proceeds.
*Anti-scope:* no seccomp or namespace sandbox; command extractors are
unchanged.
**DONE 2026-10-23 (Wave A), wall-clock rule missed and accepted.** One
long-lived child (one process per document measured 4.6x). On 200 PDFs: 200 of
200 byte-identical; isolated 19.0 s against 18.1 s in-process, ratio 1.0535
against the 1.05 bar. An earlier pass over 161 of the same PDFs, with a colder
cache, measured 1.019. The cost is a fixed ~4.5 ms per document of IPC, so the
ratio rises as extraction gets faster. Accepted by the user (decision log,
2026-10-23 gate). Log: `~/.cache/cementic-waves/isolation_measure.log`.

### Retrieval

**Lexical arm, after 2a closes.** The inner `LIMIT :pool` in `lexical_sql`
(`vector_store.py:197-205`) has no ORDER BY, so for a common term the 2000-row
pool is roughly the oldest rows. Ordering it is not the fix, because ranking
every match is the recorded hang under "Two performance traps". Measure whether
the sample bias moves the harness at all by scoring pools of 2000 and 10000, and
either raise the pool or document it as an unranked sample. Separately, scope
`lexical_should_lead`'s rarity probe (`search.py:503-515`) to the searched
revisions, the way `lexical_sql` scopes its arm. Make the non-hybrid and
one-arm-empty paths (`search.py:295, 476-477`) return one row per document,
like the fused path.
*Ends when:* harness `score` before and after shows no set losing more than one
query, 0.017, on recall@1 or recall@10, and the verdict is recorded here.
**DONE 2026-10-23 (Wave B).** Before (`c55c4b2`) against after (`5505ebc`): no
set moved except `phrase-typo` recall@10, 0.217 to 0.233. Pool 2000 against
10000 on the after code: identical on all six sets, so the pool stays 2000 and
is documented as an unranked sample (`search.lexical_candidate_pool`). The
rarity probe could not take the scope under its LIMIT, which leaves the GIN
index (`lexical_sql`'s 2026-09-06 note); it marks each sampled chunk in or out
of scope instead, and `search.probe_documents` counts every sampled document
when the 400-chunk sample is full. `EXPLAIN ANALYZE` old against new: same
Bitmap Index Scan on `ix_chunks_v2_fts`, 0.4-6.9 ms for both on four terms.
*Known limits, unchanged from before:* a term that fills the sample from at
most 20 documents still looks rare; at `-n` near 50 the over-fetch has no
headroom, so a search can return fewer documents than asked. Logs:
`~/.cache/cementic-waves/lexical-*.run.log`, `explain_probe.log`.

#### Retrieval Phase 2 — the single rebuild, batched

Everything here re-versions a profile. Decide all of it, then run once — the
cost of missing one is another full rebuild.

**2a. Reconsider the embedding model.** What the rebuild authorisation actually
buys, and it dominates every ranking change. Current
`nomic-embed-text-v2-moe` at `n_ctx = 512` forces `chunk_size = 320`
(`cementic doctor`, 2026-09-18). The v1.5
analysis (below, under "Rejected by measurement") already costed the prize: a 2048-token window supports
`chunk_size` near 1,300, cutting the corpus from ~2.3M chunks to ~575k and the
vector table from 18 GB to ~4.5 GB. v1.5 lost on retrieval quality; the reason
to want the window did not. Candidate GGUF models need a fresh check — no model
is recommended here, and any name predating this line is stale. Method is Phase
0's, on a 1,000-paper sample *(run at 500, an agent-decided deviation: about
5M tokens per candidate at two chunk sizes)* with the stored index as control, before
committing ~108 h.

**CLOSED 2026-10-23 — stay on v2-moe; no candidate passes the pre-registered rules.**
2b-2d are now judged alone. History: instrument built 2026-09-24, Gemma run
2026-09-29, Qwen3 and Harrier run 2026-10-23.
`measure_retrieval_quality.py compare-models` replaces the v1.5 script in
`~/.cache/cementic-igpu/calibration/` (not yet deleted; delete it once a full
run has completed). **Before deleting, move out `calibrate.sh` and its `*-cpu`
artifacts:** that directory also holds the only canary recalibration script
(see "Live residuals of closed records" → canary). Each of 500 seeded papers contributes one 2,000-token body
span (stored chunks 2-9, skipping the title page), embedded at the stored
320-token chunking and at 1,300 with overlap 325. That fixes the v1.5 run's
stated flaw, which compared a long-window model only at 320. Queries are the
paper's title and one verbatim phrase from the span; a document ranks by its
best chunk. Arms: stored v2-moe vectors (the control, paired with fresh v2-moe
queries, as production search does), fresh v2-moe at 320 (the noise floor),
and each candidate at both sizes. Each model is served by the live daemon's
own build (10605) on port 11557, and the harness caches after every finished
step under `~/.cache/cementic-model-compare/`.

*Candidates, checked 2026-09-24:* Qwen3-Embedding-0.6B (official Q8_0,
Apache-2.0, 32k window, 1024 dims, last-token pooling), EmbeddingGemma-300M
(ggml-org Q8_0, Gemma licence, 2k window, 768 dims), Harrier-oss-v1-0.6b
(MIT, April 2026, Qwen3 architecture; only community GGUFs, mradermacher's
used). All three GGUFs append their own end-of-text token (`/tokenize`), so
nothing adds one. All three are in `models/`, gitignored.

*Throughput through llama-server, under load average 16-30 from other work:*

| model | chunks | tokens/s, 8-paper smoke | tokens/s, 500-paper run |
| --- | --- | --- | --- |
| v2-moe | 320 | 568 | 838 |
| EmbeddingGemma | 320 | 1,036 | 902 |
| EmbeddingGemma | 1,300 | 1,164 | 609 (stopped at 40%, not saved) |
| Qwen3-0.6B | 320 / 1,300 | 124 / 138 | 277 / 253 |
| Harrier-0.6B | 320 / 1,300 | 217 / 209 | 393 / 290 |

The absolute numbers are load-bound (v2-moe benched 754 under load against
2,468 recorded idle), so read ratios. Qwen3 and Harrier run 2.6-4.6x slower
than v2-moe, which puts their projected rebuild above the pre-registered
threshold of about twice today's ~108 h. They still get scored, but a win
comes back as a speed-versus-quality decision, not a go. EmbeddingGemma is the
only candidate at or above v2-moe's speed.

*Quality so far:* the 8-paper smoke saturated recall and decides nothing; it
verified the pipeline (fresh v2-moe margin 0.1286 against stored 0.1285, zero
misaligned chunks, zero refusals).

**RUN 2026-09-29 — EmbeddingGemma fails.** 500
papers (sample `8d3c95f989f5`), run in the user's terminal, log
`~/.cache/cementic-model-compare-gemma.log`. Recall@1, with the paired sign
test against stored v2-moe:

| arm | title r@1 | title better/worse, p | phrase r@1 | phrase better/worse, p |
| --- | --- | --- | --- | --- |
| v2-moe stored@320 | 0.850 | control | 0.301 | control |
| v2-moe fresh@320 | 0.848 | 2/2, 1 | 0.299 | 99/9, 2.6e-20 |
| Gemma@320 | 0.890 | 54/31, 0.017 | 0.234 | 171/224, 0.0088 |
| Gemma@1300 | 0.874 | 52/34, 0.066 | 0.216 | 170/238, 0.00089 |

Verdict: Gemma@1300 fails two of the three rules. Its title gain misses
p < 0.01, and it loses on phrases (recall@1 0.216 against 0.301, MRR 0.302
against 0.381). Gemma@320 fails the same two. The query and document prefixes
are the model card's (`task: search result | query: `, `title: none | text: `),
so a prompt mismatch does not explain the phrase loss. Throughput is not
comparable across the two runs: Gemma ran at 1,246 / 1,025 tok/s under load
6-9, and v2-moe ran at 838 under load 16-30.

Noise-floor anomaly, **RESOLVED 2026-10-23 (`0d0aae6`): a scoring defect.**
The 21 chunks fresh v2-moe refused are dot-leader tables of contents, which sit
in the stored index as hub vectors outranking the gold; `score_arm` dropped
them from the fresh arm only. `compare-models` now scores every arm of a
granularity on the rows all arms embedded (3,979 of 4,000 at 320). On that
pool fresh against stored is 20/15 on phrases, p = 0.50, so the noise floor is
null. Rescoring the cached arms moves phrase recall@1 by at most 0.003 and
changes no 2a verdict.

**RUN 2026-10-23 — Qwen3 and Harrier fail; 2a closes on v2-moe.** Same
sample `8d3c95f989f5`, run in the user's terminal, log
`~/.cache/cementic-model-compare-all.log`. Sign test against stored v2-moe:

| arm | title r@1 | title better/worse, p | phrase r@1 | phrase r@10 | phrase better/worse, p | tok/s |
| --- | --- | --- | --- | --- | --- | --- |
| v2-moe stored@320 | 0.850 | control | 0.301 | 0.545 | control | 838 |
| Qwen3@320 | 0.876 | 55/27, 0.0026 | 0.236 | 0.533 | 169/223, 0.0074 | 277 |
| Qwen3@1300 | 0.894 | 61/25, 0.00013 | 0.238 | 0.473 | 161/235, 0.00023 | 253 |
| Harrier@320 | 0.906 | 59/24, 0.00015 | 0.230 | 0.513 | 167/220, 0.0081 | 393 |
| Harrier@1300 | 0.920 | 63/16, 9.4e-08 | 0.246 | 0.481 | 163/234, 0.00043 | 290 |

Verdict: both pass the title rule at 1,300 and both fail "not lose on
phrases", so no candidate wins. Harrier@1300 is the strongest title arm
measured (+0.070 recall@1). Its phrase loss reaches recall@10 too (0.481
against 0.545), so routing to the lexical arm cannot be assumed to cover it.
By throughput ratio, a Harrier@1300 rebuild projects to about 270 h and a
Qwen3@1300 rebuild to about 310 h, against ~108 h today. Both are above the 2x
threshold. The verdict does not depend on the noise-floor anomaly below.

*Pre-registered rules (2026-09-24):* a candidate at 1,300 must beat stored
v2-moe on title queries by a paired sign test at p < 0.01, not lose on
phrases, and gain more margin than fresh-versus-stored v2-moe does. No winner
closes 2a as "stay on v2-moe", and 2b-2d are then judged alone. A winner whose
projected rebuild exceeds ~2x today's goes to the user with the number.

*Expected ceiling of the payoff:* a better embedding can move title recall@1,
where the vector arm leads, and recall@10 / MRR everywhere. It cannot move
phrase recall@1, which routing owns (Phase 1 step 2).

**2b. The three riders the v1.5 section parked.** Unchanged and specified
under "Rejected by measurement — v1.5" below: drop punctuation-dominated chunks at chunk time, re-derive
`chunk_size` against the chosen model's `/tokenize`, remove the `use_ocr` knob.
Their *ends when* conditions stand as written.

**2c. Structure-aware chunk boundaries.** From txtai, verified in source: the
extractor writes a separator at page breaks and headings (`htmltomd.py:120`,
`:224`) and the chunker splits on it when present, falling back to blank-line
runs when absent (`segmentation.py:148-149`). One character is the entire
protocol between the two stages — no import, no shared type, and the chunker
stays a pure function. `pymupdf4llm` already emits Markdown headings to hang it
on. Keep the token window as fallback and as the hard cap: this is a boundary
*preference*, not a new chunker, and it adds no dependency.

**2d. Narrow the extractor-registry fingerprint.** `TODO.md`'s parked item,
whose stated trigger is "anything else forces a rebuild". This is that day; it
rides along free.

**2e. De-hyphenate at extract time.** Restored from Phase 0's known artefact:
*Known artefact:* one accepted phrase is `augmentations by max- imizing the
agreement` — PDF line-break hyphenation surviving into stored chunk text. It
splits words across both arms' term space. A de-hyphenation pass at extract
time re-versions the extractor profile, so it is nearly free as a Phase 2
rider and expensive at any other time.

*Anti-scope, so nobody re-derives it:* no log-odds or convex score fusion —
Phase 1 step 2 buys the same thing more cheaply *(stale reason: that step was
closed on latency 2026-09-24; the anti-scope stands because the routing ceiling
equals the Phase 0 bar, so no fusion rule can beat it)*, and txtai's implementation
cites a paper absent from its own tree (`hybrid.py:232`); no chonkie or NLTK
chunker (2c does it with a separator); no second embedding provider added
merely to exercise a one-entry registry; no Postgres search extension.

**Rider measurement (scheduled 2026-10-23, Wave R).** Implement 2b
(punctuation-dominated chunk drop), 2c (structure-aware boundaries) and 2e
(de-hyphenation) as pure functions, not wired into the pipeline. Add one
harness arm that applies all three to the spans of sample `8d3c95f989f5` and
embeds with v2-moe at 320. 2d moves no vector and is not scored.
*Built 2026-10-23 (`0d0aae6`, `measure_retrieval_quality.py riders`).* What
the sample's 500 spans give the riders to act on: 6,228 line-break hyphen
shapes (5,765 joined; about 1 false join in a hand check of 40), 75 of 4,000
chunks punctuation-dominated (all 21 refused chunks among them), and almost
nothing for 2c: 27 Markdown heading lines in 9 spans, mostly Python comments,
because the sample is raw text-layer extraction. The verdict therefore rests
on 2b and 2e. A diagnostic row with only 2b's chunks removed separates them.
*Pre-registered rule:* the riders arm, paired against fresh v2-moe at 320
without riders, must beat it on title or phrase recall@1 by sign test at
p < 0.01, and must not lose on the other. Pass: Wave D runs. Fail: park 2b, 2c
and 2e with the numbers, and Wave D is empty.
*Ends when:* the verdict and its table are recorded here.
**RUN 2026-10-23: FAIL — 2b, 2c and 2e PARKED, Wave D empty.** Riders against
the fresh control on recall@1: title 11 better / 10 worse (p = 1), phrase
16 / 21 (p = 0.51). Embedding: 3,955 chunks, 1,331,920 tokens in 1,377 s.

| Arm (sample `8d3c95f989f5`) | title R@1 | title R@10 | phrase R@1 | phrase R@10 |
|---|---|---|---|---|
| stored@320 | 0.850 | 0.974 | 0.299 | 0.545 |
| control: fresh v2-moe@320 | 0.848 | 0.974 | 0.299 | 0.545 |
| control without 2b chunks | 0.846 | 0.970 | 0.291 | 0.539 |
| riders (2b+2c+2e) | 0.850 | 0.966 | 0.289 | 0.535 |

Dropping 2b's 75 chunks alone moves phrase rankings on 148 queries (141 better
at any rank, 7 worse) yet lowers recall@1, so the ranks it improves are below
the top. *Revisit when:* a rebuild is authorized for another reason; the
riders are free to ride it, since they did not hurt. Log:
`~/.cache/cementic-waves/rider-arm.log`.
*Re-checked 2026-11-30 after A1's `UNRANKED` fix: unchanged, FAIL stands*
(Wave A Phase 1 item 4; `rider-arm-rescore-2026-11-30.log` beside it).
*Anti-scope:* no per-rider attribution and no new chunk size; 2b's re-derived
`chunk_size` rides along only if the rebuild runs.

**The rebuild runs only after** the rider measurement passes, and after correctness steps 2 and 4, the schema
retrofits, the embed planner, and extraction isolation are in.

**Fuzzy matching (opened 2026-09-19 as Phase 1 step 3) — scheduled 2026-10-23, Wave R.**
No rebuild, no re-versioning, independent of everything above; ordered last
within Phase 1 because it is the only item here with no measured target yet.

The gap, measured: a query one character off its document retrieves nothing
lexically (60/60 typo'd phrases returned zero rows) and lands at fused recall@10
0.233 on the vector arm alone. Every number this project has ever reported is on
queries spelled exactly as the corpus spells them, so the whole eval is blind to
the case — which is the one a person searching their own library from memory is
most likely to produce.

*Not yet a decision.* Three candidates, none costed: `pg_trgm` similarity as a
fallback only when the lexical arm returns zero rows (narrow, adds an extension
and an index); relaxing `plainto_tsquery`'s conjunction to an OR-with-threshold
(no extension, but it changes recall on every query, not just typo'd ones); or
accepting the vector arm as the only typo path (Phase 2a kept v2-moe, so no
model change moves 0.233).

*Ends when:* one of the three is chosen with a measured recall@10 on
`phrase-typo` to justify it, or the item is closed as "not worth it" with the
0.233 recorded as the accepted floor.
**CHOSEN 2026-10-23: relaxed OR, as a fallback only.** Fuzzy run on the live
corpus (`fuzzy --no-trigram`, 240 queries, 256 s), recall@10:

| Set (n = 60) | shipped | relaxed OR, every query | relaxed OR, only when the lexical arm is empty |
|---|---|---|---|
| phrase | 1.000 | 0.817 | 1.000 |
| phrase-reordered | 1.000 | 0.783 | 1.000 |
| phrase-dropped | 0.950 | 0.650 | 0.950 |
| phrase-typo | 0.233 | 0.650 | 0.650 (29 better, 0 worse) |

Replacing the arm loses 30-35 queries on every exact set; as a fallback it
fires only where the lexical arm is empty (all 60 typo'd queries, none of the
others), so it changes nothing else. The fallback column is computed offline
from the saved records (`~/.cache/cementic-waves/fuzzy-records.json`).
Recall@1 is 0.100 in every cell. Implementation is "Typo fallback" under
"Waves". *Ends when:* it lands and harness `score` shows `phrase-typo`
recall@10 near 0.650 with no other set losing more than one query.
**DONE 2026-10-23.** Harness `score`, main (`18e89cb`) against the fallback
(`78320ff`), recall@10:

| Set (n = 60) | main | fallback |
|---|---|---|
| phrase | 1.000 | 1.000 |
| phrase-dropped | 0.950 | 0.950 |
| phrase-reordered | 1.000 | 1.000 |
| phrase-typo | 0.233 | 0.650 |
| rare-token | 0.983 | 0.983 |
| title | 0.867 | 0.883 |

Recall@1 is unchanged on every set. `check.sh` with pg passed on the branch.
**Trigram without an index: not viable (2026-10-23).** A probe of 20,000
chunks took 7.65 s, so `similarity`/`word_similarity` over the ~2.3M chunks is
about 879 s per query on one core, and the full measurement about 14.6 h. Not
run. The relaxed-OR candidate needs no scan and is measured alone in Wave B's
gate (`fuzzy --no-trigram`). The trigram candidate stays open only as an
indexed one. *Revisit when:* relaxed OR fails on `phrase-typo` and a GIN
trigram index on `chunks_v2.content` is costed (build time and size).
~~**Do not start this before Phase 1 step 2**~~ — moot since 2026-09-24:
step 2 is closed and nothing is about to be deleted, so this item is no
longer blocked, only unscheduled.

### Packaging, docs and deletions

Independent of the code phases, except where noted.

- **systemd: ship a copy of the live unit.** Replace the five units in
  `packaging/systemd/` with a templated copy of
  `~/dotfiles/.config/systemd/user/cementic@.service`. Template the paths and
  state that it needs `daemon_autostart = true`. Use `cementic run` once that
  step has landed. Point `docs/setup.md:77` and `docs/operations.md:35` at it.
  Dotfiles stay untouched. The decision log records the accepted drift.
  *Ends when:* the copy starts under `systemctl --user` from a checkout at a
  path other than `~/projects/cementic`.
  **DONE 2026-10-23 (Wave B).** Started as `cementic-copytest@copytest` from
  `~/.cache/cementic-waves/wt-81f9392a9580`, active at 15 s and 30 s, beside
  `cementic@papers`. That needed its own state and log paths: the defaults are
  shared, so a second instance reports "already running" and loops. The
  template now says so; the dotfiles unit's comment still claims a second
  instance just works.
- **Shared-machine warning.** Add it to `docs/setup.md` and the template README:
  the default Postgres role is superuser `cementic`/`cementic`. Give the
  `ALTER ROLE` command. *Ends when:* both docs carry it.
- **Delete dead and duplicate code.** **DONE, on main since 2026-10-23 (`a4eeb5b`).**
  - `vector_store.backfill_filter_columns_sql` and `enforce_filter_columns_sql`,
    which have zero callers.
  - `tests/integration/test_runner.py`, after folding its two unique cases into
    the unit file.
  - `scripts/measure_embedding_claim_scale.py` and
    `scripts/measure_index_build_order.py`. No doc names either, and the second
    imports a private test helper.

  *Ends when:* every check passes.
- **Structural debounce tests.** **DONE, on main since 2026-10-23 (`a4eeb5b`).** Replace the four wall-clock tests
  (`tests/integration/test_source_watcher.py:336-389`) with an injected timer.
  *Ends when:* no `time.sleep` remains in them.
- **Doc anchors.** **DONE, on main since 2026-10-23 (`a4eeb5b`).** Both docs that count gates say six. Fix TODO.md's three dead anchors: `tests/unit/conftest.py`
  and two README headings removed in `6df8ab9`. State one gate count everywhere.
  *Ends when:* every path TODO.md cites exists.
- **`tool-cementic` skill.** It lives outside the repo and is not writable by
  agents. If a surface it names changes, hand the user the edit. Today it uses
  only `-n` and `-c`, so likely nothing.

### Release 0.3.0

Bump `pyproject.toml`, `uv lock`, write the CHANGELOG entry per its tag-time
policy, tag, push, then `uv tool upgrade cementic`. The push is outward-facing,
so it needs the user's go at the time.
*Ends when:* `cementic --version` from PATH prints `0.3.0`.
**DONE 2026-10-23:** tag `v0.3.0` on `cae3b13`, pushed; PATH prints `0.3.0`.

### Not doing (so nobody re-derives it)

- **Merging `status` into `collection list`:** reaffirmed 2026-10-22.
- **A per-install Postgres password:** see the decision log.
- **`llama-server --api-key`:** a local-user port squat is out of scope for a
  single-user tool.
- **The `RUNNING`-before-startup ordering:** the 2026-08 verdict under
  "Deliberately not done" stands. It is a two-line fix only if
  `PipelineWorker.start` is open anyway.
- **A TOML parse cache:** same section.
- **Pinning CI actions to SHAs:** major tags are acceptable for a personal repo.

## Closed records

One line each: verdict, the numbers later steps cite, and a pointer. The full
text of every record is `git show 73b5d4c:PLAN.md`.

- **Hybrid retrieval execution order (2026-09-07), CLOSED 2026-09-10.** The
  leading arm owns rank 1 and fusion owns the rest (`hybrid.py`). Lexical-lead
  routing fires on a single identifier-shaped token in at most 20 documents,
  the threshold set D's document-frequency bands gave. The GIN index is built
  up front, because it costs 0.1% of import wall clock. Commits `36c73ff`,
  `45ed214`, `03f443d`, `64b24d4`. Risks that remain are under "Decided — hybrid
  lexical + vector retrieval".
- **CLI-surface audit step 1 (2026-09-10), DONE.** README's `search --json`
  field count is fixed, and `verify_postgres_container.sh` no longer calls the
  removed `status --doctor`. Steps 2-6 moved into the execution order.
- **v1.5 migration (2026-09-05), CLOSED, the gate failed.** On 1,000 papers,
  v1.5 had recall@1 0.6590 against v2-moe's 0.7170, with sign test
  p = 8.9e-09. The stored-index control arm scored 0.7200 / 0.8860 / 0.7812
  (recall@1 / recall@10 / MRR). The canary shipped in `06f7d62`.
- **Retrieval Phase 0 (2026-09-18), DONE.** The harness is
  `scripts/measure_retrieval_quality.py`, with instrument `eval/queries.json`,
  60 queries per set. Baseline recall@1 / recall@10 / MRR: rare-token
  0.633 / 0.817 / 0.689, title 0.783 / 0.883 / 0.817, phrase 0.117 / 1.000 / 0.348.
  **The bar any rank-1 change must clear is recall@1 ≥ 0.650 rare-token,
  ≥ 0.783 title, ≥ 0.967 phrase.** The perturbed phrase sets are diagnostics,
  not gates. The typo set's lexical arm returns 0/60 rows, and fused recall@10
  is 0.233.
- **Retrieval Phase 1 step 1, over-fetch (2026-09-19), CLOSED.** The per-arm
  fetch multiple is 5, capped at `MAX_SEARCH_RESULTS`, and costs no measurable
  latency. Nothing was measured above 50 per arm, so if the multiple is ever
  raised, re-measure rather than extrapolate. The step exposed chunk-count RRF scoring, fixed in `1e0bd7d` by
  fusing documents, not chunks. Rare-token recall@10 rose to 0.983, and
  recall@1 was unchanged everywhere.
- **Retrieval Phase 1 step 2, reranker (2026-09-24), CLOSED on latency.**
  Router mode passes cementic's alias check but needs two fixes: `/tokenize`
  must send a `model` field, and the supervisor's `--alias` command-line match
  does not see a router launch. 50 chunks take 16.9 s best-of-5 against a
  500 ms bar. Benchmarking `ts_rank` against BM25 stays withdrawn, because
  BM25 inherits the same `plainto_tsquery` conjunction and cannot fix typo
  recall. The `lead` ablation showed per-query oracle routing
  equals the Phase 0 bar exactly, and that deleting `lead` bare loses 36
  rare-token and 13 title queries. A reranker an order of magnitude smaller
  over the top 10 only was never measured. Logs: `~/.cache/cementic-router/`,
  `~/.cache/cementic-eval-lead-ablate.log`.
- **Full-text index reports its own absence (2026-09-12), DONE.**
  `collection reindex` builds it, `doctor`'s `lexical_index` check names its
  state, and an invalid leftover is dropped before the rebuild.
- **Document identity (2026-09-09), DONE.** The invariant to keep: **any code
  path that removes chunks clears the chunking's `source_content_hash` in the
  same statement.** A file is the same document when its stored path still
  resolves to it. Fixed by `38b0bdd`, `e755474`, `cae580c`, `7645182`.
- **External command extractor (2026-09-03), DONE** in `935bf45`. The residual
  risk is that a version command printing a constant cannot be detected, so
  `doctor` shows what was recorded for a human to check. The contract and the
  fallback rule are under "Live residuals of closed records".
- **Query-first embed scheduling (2026-09-01), DONE.** It shipped as
  `embed_submit_batch_size` and `db.SearchActivity`. Still open: HNSW insert
  cost growing with the graph, host contention, and pgvector index maintenance
  as explanations for the embed-rate decay from 5.5 to 4.0.
- **Build the ANN index up front (2026-08-13), TAKEN.**
  `ensure_revision_ann_index_up_front`, HNSW only. DiskANN keeps build-at-ready
  because it is unmeasured.
- **Server drift detected by a canary (2026-09-05), IMPLEMENTED** in
  `canary.py` and `doctor`'s `embedding_canary`. Left undone deliberately: a
  `doctor --restamp` front door, and canaries for collections that never index
  again.

## Design decisions (with their residuals)

### Decided — the CLI surface after the `llm` audit (2026-09-10)

Evidence, the full command inventory and the `llm` comparison are in
`notes/design-cli-surface.html` (gitignored). The completed steps are under "Closed execution
record (2026-10-22)" → "User-facing CLI". This block holds only what a later reader would otherwise
re-derive: why the audit cut nothing, and which directions are closed.

**The comparison is the front door, not the engine.** `llm` needs no daemon, no
PostgreSQL and no systemd, which is the shape this document's own principles
ask for, so the pull to copy it is real. It buys that shape by not doing
cementic's job: no chunking, no PDF extraction, no watching, and a search that
registers a Python function and linear-scans every row — minutes on 2.3M chunks
where cementic answers in 1–2 s. So the audit compared four things only: command
count, output contract, what a script can do with the output, and what must be
running first. *Rejected:* dropping PostgreSQL or the daemon. That ports `llm`'s
premise (a small SQLite corpus) along with its mechanism.

**Nothing was cut, and the criterion is worth stating because it was lenient.**
All 21 leaf commands appear in README and in at least one test. The test applied
was "does deleting this save anything", and for a thin wrapper the answer is
almost always no. A stricter test — "does this cost a reader attention" — would
have cut more, and the honest answer to that cost is better help output, not
fewer capabilities: a user meets 8 leaf commands and 4 groups entered
deliberately. *Reopen if:* you decide the surface is too large to hold in your
head, in which case the target is the groups, not the leaves.

**The composability principle overstated the design, so the principle changed.**
`extract | chunk | embed` runs, but nothing consumes its output and nothing can.
A vector is only searchable inside a revision pinning an extractor profile, a
chunk profile and an embedding profile plus fingerprints, which is exactly what
lets a new model build while the old one stays searchable. A hand-injected
vector carries none of that, so an ingest command must either record a false
provenance or take every profile id as an argument, at which point it is not a
filter. *Rejected:* an ingest command **for embedded JSONL**, and
`search --vector`. The Design principles entry was narrowed instead
(2026-09-10). **Scope, spelled out 2026-09-12 because the line above read
wider than it is:** what is rejected is ingesting *vectors*. `TODO.md`'s
`cementic add <path>` ingests a *file* through the ordinary pipeline, which
creates its own provenance, and is untouched by this.

**The supervisor stays; the inversion it created does not.** Six commands and
~630 lines (`supervisor.py` 268, `filelock.py` 69, `start`/`stop` handlers 290)
reimplement supervision systemd provides, and this machine's deployment uses
none of it — `cementic@.service` runs `python -m cementic.runner` with
`Restart=always` and health-checks by `curl`. *Rejected:* deleting `start` and
`stop`. The evidence says the author does not use them, not that nobody needs
them; README leads with `start`, macOS has no systemd, and keeping working
tested code costs nothing. The asymmetry decided it: deletion is irreversible
with a hypothetical beneficiary, promotion is additive with a beneficiary
running now. What remains is that the used entry point is an internal module the
user's own unit names directly, and an internal module carries no stability
promise — an ordinary refactor could break a live service silently.

**Rejected — unifying the `--force` short forms.** `-f/--force` on `collection
promote` and `reindex`, bare `--force` on `collection remove`, `stop`, `config
init` and `init postgres`. A breaking change to muscle memory for a consistency
nobody has tripped over. *Reopen when:* someone reports it.

### Decided — hybrid lexical + vector retrieval (2026-09-07) — DONE

Shipped 2026-09-09. A dense embedding cannot recover a rare exact token, so
vector-only search found the right paper for 7 of 150 rare-token queries, and
hybrid found it every time (recall@10 0.047 to 1.000). Plain RRF loses rank 1
on both query kinds, so the leading arm owns rank 1 and fusion owns the rest.
Full measurements: `git show 73b5d4c:PLAN.md`. What stays live:

**Resolved 2026-09-12 — maintaining this index per insert costs 82% of its
size.** The live index read 1,121 MB against 617 MB for a fresh rebuild of the
same rows, and `REINDEX INDEX CONCURRENTLY` recovered it in 6.0 min with search
up throughout. Build memory, corpus growth and dead tuples were each ruled out.

**What this changes.** The up-front decision stands — its argument was wall
clock and correctness-at-every-moment, and those hold — but it now reads: +82%
index size until rebuilt, recoverable in 6 min whenever a bulk import ends.
That step is in README's hybrid section as `REINDEX INDEX CONCURRENTLY`,
deliberately manual: size is not a correctness fault, `doctor` cannot judge it
without building the alternative, and `collection reindex` only rebuilds an
index that is missing or invalid. *Reopen if:* a later measurement shows the
maintained index costs latency as well as space. It did not here — 291 ms
against 342 ms for the non-embedding half of a search, inside one arm's own
80 ms spread, so no speedup is claimed.

**Risk — the precondition is unmeasured.** All of this assumes real queries are
identifier-shaped. Nobody has looked at one; sets A and C are synthetic by
construction. If such queries are a small fraction of real use then this is a
well-measured solution to a problem the corpus does not have, and set A's 0.047
does not change that. **This gated step 5 of the closed hybrid execution order, which shipped anyway**, so the gate
was passed by decision rather than by measurement — the strongest reason to
distrust this section is that its own precondition was never checked. Cheap
counter: log query strings and timestamps locally and read the mix.
*Revisit when:* a week of real query logs exists, or hybrid is suspected of
hurting an ordinary semantic search.

**Resolved — the probe index has a declared home.** The hand-made
`chunks_v2_fts_probe` is gone and `ix_chunks_v2_fts` replaced it, created by
`ensure_lexical_index` (`db.py:461`) from `create_tables` (`db.py:569`), so a
fresh database gets one. Verified 2026-09-10 against the live database, which
carries `ix_chunks_v2_fts` and no probe index.

**Risk — the harness is not version controlled.** Every number in this section
came from `notes/probe_hybrid_retrieval.py`, and `notes/` is gitignored by the
project's own decision. The results survive here; the code that produced them
would not survive a `git clean`. Either exempt that one file or accept that the
measurements are reproducible only from their description. *Narrowed
2026-09-18:* Phase 0 moved on-demand measurement into the tracked
`scripts/measure_retrieval_quality.py`. Only the original probe stays untracked.

**Two performance traps, both measured rather than reasoned**, kept because
each cost an hour: `select distinct document_id … limit n` makes the planner
walk `ix_chunks_v2_document` and apply the text match as a filter, never
touching the GIN index — a token matching *nothing* then costs 8 s+ to prove
absence, and `enable_seqscan = off` does not fix it because the bad plan is an
index scan too. And `ts_rank` over every match of a common term recomputes a
tsvector per row and hangs for minutes; ranking must happen over a capped
candidate pool.

### Rejected by measurement — v1.5, and what would reopen a model swap

Verdict in "Closed records". Kept for the reopen condition, which Phase 2a is
now exercising:

**What would reopen this.** A candidate that beats v2-moe on
`compare-models.sh`, run the same way. Two facts worth carrying into that
search: a longer context is not itself worth a rebuild -- v1.5's 2048 against
v2-moe's 512 did not compensate for worse retrieval -- and v1.5 embedded ~4x
faster in the same run (3.4 against 0.8 embeds/s, partly because v2-moe's
512-token window refused five batches to v1.5's one, forcing per-text retries).
If indexing throughput ever binds harder than retrieval quality, that trade is
now measured rather than guessed.

Three changes were parked waiting for a rebuild to happen for some independent
reason, each costing a full re-embed on its own. A model swap would have been
that reason, so they were to ride along — doing them afterwards costs a second
~5-day re-embed for nothing.

What a model swap actually costs, read out of the code and the live database
rather than estimated:

- **Extraction is untouched.** The extractor profile does not change, so all
  23,064 documents are reused as they are.
- **Chunks are reused unless chunk settings change.** `build_chunk_profile_payload`
  is `chunk_size`, `chunk_overlap`, the tiktoken tokenizer and a version — the
  model is not in it. In practice the swap changes them anyway, because
  `chunk_size = 320` was chosen for this model's 512-token window. Re-chunking
  needs no GPU and no server.
- **Every chunk is re-embedded.** 2,298,558 at the measured 5.56 chunk/s is about
  five days. A longer context trades chunk count against per-chunk cost rather
  than removing the work, so treat any speedup as unmeasured until it is measured.
- **No downtime, and no mixing.** Vectors live in a table per embedding profile
  (`embedding_vectors_p6` today). The new revision builds into its own table
  while the old one stays active and searchable; `promote_revision` flips at the
  end. Cross-collection search already refuses to merge two models' scores
  (`search.py:_mixed_model_message`).
- **Disk roughly doubles until the old revision is pruned.** The database is
  21 GB, of which `embedding_vectors_p6` — vectors plus HNSW index — is 18 GB.
- **One daemon serves one model.** The server's `--alias` fingerprints what it
  loaded and the readiness check refuses a server not serving it, so a
  wrong-model answer is impossible — but indexing the new model and searching the
  old contend for port 11555. This is the trigger for `TODO.md`'s parked
  "multi-profile embedding daemon pool"; the no-code workaround is a second
  `llama-server` on another port, which is already how the iGPU setup runs.

**Chosen 2026-09-05 — `nomic-embed-text-v1.5`.**
768 dimensions (unchanged, so the vector table shape is unchanged), a longer
context than the current 512 (measured below, and it is not the 8192 the model
card advertises), Matryoshka truncation, a published
GGUF, and an embedding space shared with `nomic-embed-vision-v1.5` — which would
let figures and page images be searched alongside text without a second vector
space, the thing `Markdown as the text intermediate representation` above calls
option (b). The cost is giving up v2-moe's multilingual MoE, and v1.5 is an
older generation (MTEB 62.28 at 768 dims, per its model card).

Rejected: staying on v2-moe, which keeps the 512-token window and leaves all
three parked items parked; and going straight to a multimodal model
(`nomic-embed-multimodal-3b/7b`, `colnomic-embed-multimodal-3b/7b`), which is
3-7B parameters against v1.5's ~0.1B, needs the parallel non-Markdown path, and
has unverified llama.cpp support. v1.5's shared vision space is what makes that
a cheap follow-on rather than a competing direction.

**Load check done 2026-09-05, and it corrects the headline number.** The GGUF
already in `models/` (`nomic-embed-text-v1.5.f16.gguf`, 274 MB) loads under
b10818 and serves 768-dim vectors. But its context is **2048, not 8192**:
`n_ctx_train` in the GGUF is 2048, and llama.cpp caps the slot to it -- "the
slot context (8192) exceeds the training context of the model (2048) -
capping", after which a 3,002-token input is refused outright. The card's 8192
comes from RoPE scaling that this conversion does not carry.

8192 *can* be forced -- `--rope-scaling yarn --rope-scale 4` loads at
`n_ctx_slot = 8192` and embeds a 3,000-word input fine -- but that is untested
for quality, and the flags do not match what the card specifies (dynamic NTK
scaling, factor 2.0). Treat scaled RoPE as its own experiment, not as a
config line.

So the honest gain is **4x the current window, not 16x**: 2048 tokens supports
a `chunk_size` near 1,300 against today's 320, which cuts the corpus from
~2.3M chunks to roughly 575k and the vector table from 18 GB to ~4.5 GB. Still
worth the migration; just not the number the plan was written around.

**What rides along, in the order the pipeline runs them.**

*Drop chunks that are mostly punctuation, at chunk time.* Measured on the live
corpus: of 5,025 chunks that failed the token budget, ~3,830 are dot-leader
tables of contents (`. . . . . 117 C.5.4 Proof of Claim 19`). They tokenize at
~1.59 model tokens per tiktoken token against a 1.45 bound, which is why they
overflow. They are worthless for semantic search either way, and 735 shorter
ones *did* embed and sit in the index as junk vectors. The length limit is
currently acting as an accidental filter for the rest. *Ends when:* a re-chunk
of the corpus produces no dot-leader chunks and the junk vectors are gone.

*Re-derive `chunk_size` against the model's own tokenizer, not tiktoken.* The
mismatch is the root cause of the item above. Do not simply lower it: on the
current model, clearing the observed p95 (637 model tokens) needs 249 and the
observed max (1958) needs 75, which is too small to be a useful chunk. v1.5's
measured 2048-token window changes that arithmetic entirely: the observed max
fits with room to spare, so the filter above stops being load-bearing.
*Ends when:* `chunk_size` is set from a measured token-ratio distribution
against the chosen model's `/tokenize`, recorded here.

*Remove OCR from the codebase.* See the section below; it is blocked on this
same rebuild and on the command extractor landing first.

### Parked again — remove OCR from the codebase

**Not blocked on design; it now has a rebuild to ride on.** `use_ocr` reaches
extraction only through the pymupdf4llm backend, so it is a knob that silently
does nothing under `pymupdf-raw` — `doctor` grew a warning for exactly that,
which is a guard where the fix is removing the knob. Deleting it removes
rapidocr from the picture entirely (dependency, extra, and `--with` all moot).

The cost is that `use_ocr` is a key in the extractor payload, so removing the
field changes every extraction fingerprint: `papers` re-extracts, re-chunks and
re-embeds all 2,291,555 chunks. The model migration would have paid for that
rebuild anyway, and it is not happening, so this waits for the next real reason
to rebuild. Its *other* constraint is now satisfied: the command extractor
shipped in `935bf45`, so a configured `ocrmypdf` wrapper remains an OCR route
once the knob is gone.
Pre-processing with `ocrmypdf` into `pymupdf-raw` works with no cementic code at
all and is the documented fallback — untested here, no OCR engine is installed
on this host.

### Fourth review (2026-08-14) — the lesson worth keeping

What it found and what closed each is in the note. One lesson has no other home,
because it is about how the fix itself went wrong:

**A guard is only as good as the thing its test measures.** The headline finding
was that `chunk_size` (tiktoken tokens) was pitted against `n_ctx` (the model's
own tokens), silently truncating ~30% of every full chunk. The fix lowered
`chunk_size` and added a runtime guard with a cheap pre-filter, pinned by a new
invariant test. Both the chosen constant and the test were wrong in the same way:
they measured the bare chunk, while the guard measures the *formatted* text, and
the `search_document: ` prefix adds 3 tokens. That pushed every chunk 3 tokens
past the skip threshold, so the "rare" exact-count path ran on every single
chunk — which, against a daemon that serialises requests, stalled a live
re-index for hours. The test now builds a real chunk and formats it exactly as
the client does; set back to the old value, it fails.

The same trap produced the original bug: `measure_chunk_context_fit.py` embedded
`chunk[:len*0.75]` while printing the *full* chunk's token count beside an "ok"
verdict, so the config comment citing it as proof of safety was citing a
measurement that never tested the case it claimed.

### Live residuals of closed records

Verbatim from `73b5d4c`, because each still constrains work in the execution
order or carries a revisit trigger.

**Document identity: the retirement rules.** Both "A rename re-paths" and
"Watcher identity choice" edit this code.

**Retiring a stale row may not delete chunks at all.** The reconcile retires a
row whose path is no longer its own real path — previously invisible to it,
since `_is_under_watched_roots` compares literally and a pre-move path is under
no watched root. The first guard written for it retired a row whose twin *held
chunks*, on the reasoning that the twin covered the text. An independent review
killed that: holding chunks is a membership test, so a twin one chunk into a
five-hundred-chunk document satisfies it while covering almost none of it. The
rule now is that the row must hold no chunks and a live document must already
hold its real path — retiring deletes nothing, and nothing unreplaced is
retired. Ungated, a restart on the damaged corpus would have deleted 2.3M
chunks and bought hours of re-embedding to reach the state it was already in.

**Which then required folding the twin back in.** With retirement that strict,
a duplicate pair would be permanent: the repath only fires when nothing is
registered at the scanned path, so a twin already sitting there short-circuits
every later scan. So an empty twin gives way to the row that holds the work —
the same resolution the manual repair applied to the live corpus — and a pair
that both hold chunks is left for a human, because choosing between them means
discarding one. Both halves came out of the review; the branch shipped the
first guard and the permanent duplicate it implied.

**Accepted residual from the October review, not rechecked in November.** A file
renamed while its extraction is in flight can fail with `FileNotFoundError`
and remain failed until the next `cementic start`; the old handoff recorded
acceptance of that one-document-per-worker window. Preserve this constraint
when changing rename/extraction behavior; it is not cleared by the new audit.

**External command extractor: the contract.**

**Contract, kept narrow on purpose:** argv in, text on stdout, nothing else. A
tool that writes files instead (`ocrmypdf`) gets a two-line wrapper — that is
the composition boundary, not cementic's problem. A wide contract is what turns
an early abstraction into debt.
The command extractor is never a fallback: it must be named in `backends`.

**Canary: the invariants.** The 0.99 cosine threshold sits about 100x above the
worst observed cross-build noise. The calibration table is in `73b5d4c`.

**The comparison is strict** — doctor flags any difference from the stored
vectors, and reports the cosine only to say how bad it is (~1e-9 is arithmetic
noise, below 0.999 is a changed function). Accepting a drifted build must be an
explicit act that re-stamps the canary, not a threshold that silently absorbs
it; that is the difference between a check that stays trustworthy and one that
is tuned until it never fires.

The canary must live *outside* `build_embedding_profile_payload`. Anything in
that payload moves the fingerprint and forks the corpus, which is the outcome
being avoided. The natural home is a sibling table keyed by
`embedding_profile_id` holding the texts, their vectors, and the `build_info`
string the server reported when they were taken (`/props`, today
`b10605-a130532ae`). Note that `EmbeddingProfile.config_json` is *not* the
fingerprinted payload — it carries the runtime payload `search` rebuilds a spec
from (`profiles.py:301`) — so it is not a shortcut home for this either.

Rejected:

- **Leave it and document the hole.** Free, and forgotten by exactly the person
  it would have saved.
- **Put the build in the embedding profile.** Fires on every upgrade including
  the arithmetic-class majority, each costing a full re-embed (~5 days at the
  measured 5.56 chunk/s), and makes profile construction depend on a live
  daemon, which today it does not.
- **Compare build strings in doctor.** The same false-alarm rate without the
  rebuild. A check that fires on every upgrade is a check that gets ignored.

Reproduce with `~/.cache/cementic-igpu/calibration/calibrate.sh` (it reuses
`sample.json`, so inputs stay identical); the CPU-run artifacts are preserved
alongside as `*-cpu`. Note for whoever repeats this: absence of Vulkan lines in
the server log does **not** mean CPU — the known-GPU run from 2026-08-24 has
none either. Check `llama-server --list-devices`, and remember an agent shell
sees no GPU at all.

**Left undone deliberately.** Re-stamping is a row delete plus one indexing
run, which capture's store-if-absent rule already makes correct; a
`cementic doctor --restamp` would be a nicer front door for it, and is not
worth a command until a real build upgrade makes someone want it. Capture is
also indexing-only: a collection that never indexes again keeps no canary, so
the check reports honestly that it has nothing to replay rather than inventing
a reference from today's server.

**Query-first scheduling: what is parked, and the ceiling.**

3. **Abort in-flight on lease activity** — possible (b10605 cancels queued
   tasks ≤ ~1 s on client disconnect) but not built: Layer 1 shrinks the
   quantum until aborting saves ≤ ~1 s. Seam left open.

Parked with triggers: a second query-side llama-server (Vespa's documented
practice; the strong fix if Layers 1–2 measure insufficient — costs runtime-
fingerprint work and resident memory) and an upstream llama.cpp patch exposing
the internal front-of-queue path as a `priority` field on embeddings.

What survives: the fixed ~0.36 s per request is measured and real, so
sub-batching does cost *something*; and a hard ceiling was found that bounds
any work here — `--ubatch-size` is 512 while chunks average ~318 model tokens,
so about one chunk fits per forward pass and one slot took 300 of 400 launches
with 32 tasks queued. Request size cannot buy concurrency the physical batch
has no room for. Raising `n_ctx`/ubatch is the untested lever and changes the
runtime fingerprint, so the server must restart for it.

### Deliberately not done

Judged not worth fixing, with the reason. Full history:
`git show 73b5d4c:PLAN.md`.

- **ANN pre-filter recall on shared vector tables:** inherent to ANN plus
  post-filter. The actionable slice was purging vectors of deleted documents,
  and that is done.
- **DiskANN with inner-product `storage_layout`:** unreachable while only cosine
  exists.
- **Text policy by filename** (`embedding_text.py:33`): a renamed GGUF gets the
  wrong prefixes. Reading GGUF metadata is the real fix, and it is deferred.
  Model *identity* is already a content digest.
- **TOML parsed once per settings source,** about 9x per `Config`. A cache keyed
  on path and mtime risks stale reads on coarse-mtime filesystems for a
  millisecond win. *Revisit when:* config load shows up in a profile.
- **Three trim candidates stay:** `_llama_daemon_runtime_status`, `_state`, and
  the `state_path is None` guards.
- **Naive `TIMESTAMP` columns:** nothing reads them, and `create_all` cannot
  migrate a column type. *Revisit when:* anything reads them.
- **`ignore_directories` replacing the defaults:** works as documented. A
  separate `additional_ignore_directories` would be a feature, not a fix.
- **The advisory-lock leak and the `RUNNING` state-write ordering:** every path
  that leaks is followed by process exit, and `start`'s liveness check corrects
  the state file. A two-line fix if those functions are open anyway.
- **The `verbose` line from 2026-08-23 is superseded.** It said `verbose`
  "correctly stays in the runtime fingerprint", and the 2026-10-22 decision log
  reverses that.

### Audit findings not fixed (2026-08-24)

Checked against the real 22,246-file corpus and **not present**, so reachable in
principle but not here: filenames containing `[` (would break
`status --verbose`), non-UTF-8 filenames (the bare `.decode()` calls in
`source_watcher.py`), and paths over about 2,600 bytes (btree limit on
`ix_source_documents_collection_source`).

Still live, carried into the live order: the mid-scan `ready` transition is B5
there. The three corpus-shaped items above were checked and are not present at
this corpus.

## Road to v1

All four must hold before a 1.0 tag; none is scheduled work yet:

1. **Soak time under real use** — weeks of daily driving on the live corpus
   without surprises. Confidence comes from use, not review passes.
2. **More features first** — some of `TODO.md` belongs in a v1: more
   extractors (`.docx`/`.html`/`.epub`), `cementic add`, richer search
   output. Which subset is a decision for when v1 planning starts.
3. **Config/CLI stability confidence** — the config schema and CLI surface
   should stop moving; recent review cycles changed both repeatedly. A signal:
   several consecutive releases with no breaking config/CLI change.
4. **Multi-platform verification** — macOS (and possibly Windows) actually
   tested rather than "best-effort", since the README ships install
   instructions for them.
