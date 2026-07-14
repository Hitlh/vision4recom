# vision4recom Agent Notes

This file records project-specific context and working conventions for future agent turns. Keep it updated when implementation choices, commands, data assumptions, or architecture decisions change.

## Project Goal

Build an LLM-assisted news recommendation project on MIND. The current first-stage goal is to generate natural-language profiles for news items and users, then use those profiles in downstream recommendation.

## Current Data

- Raw dataset: `MINDlarge_dev.zip` at the repository root.
- Processed files are generated under `data/processed/` by `scripts/prepare_mind.py`.
- Important processed files:
  - `news.jsonl`: one news item per line.
  - `users.jsonl`: one user per line with deduplicated `history`.
  - `behaviors.jsonl`: full behavior rows.
  - `clicks.jsonl`: history clicks only.
  - `impressions.jsonl`: candidate impressions and labels for evaluation.
  - `stats.json`: preprocessing statistics.
- Keep original MIND string IDs such as `N88753` and `U134050`; do not coerce them to integers.
- User profile generation should use `history` only by default. Do not use current impression labels for profile construction unless leakage boundaries are explicitly redesigned.

## Preprocessing

Run:

```bash
python scripts/prepare_mind.py \
  --zip MINDlarge_dev.zip \
  --out data/processed \
  --overwrite
```

Known preprocessing stats from the current MINDlarge dev file:

- `num_news`: 72023
- `num_behaviors`: 376471
- `num_users`: 255990
- average user history length: 25.296
- median user history length: 15
- parse errors and missing news IDs were 0 in the latest run.

## Item Agent

Implemented as a self-contained ReAct/tool-calling agent under `vision4recom/`.

Main files:

- `vision4recom/data/mind_store.py`: loads `news.jsonl` and builds entity/category indexes.
- `vision4recom/tools/item_tools.py`: item tools.
- `vision4recom/agents/item_agent.py`: ReAct-style item profile agent.
- `vision4recom/llm/`: local LLM provider abstractions. Do not import sibling-repo `rag_agent`.
- `scripts/build_item_profiles.py`: batch item profile generation.

Enabled tools:

- `news_info`: return category, subcategory, title, abstract, and entities for one news item.
- `related_by_entity`: retrieve news sharing title/abstract entities.
- `related_by_category`: retrieve news from the same category/subcategory.

Output target:

- `data/agent/item_profiles.jsonl`
- optional traces: `data/agent/item_profile_traces.jsonl`

Default model:

- `gpt-4o`, configured by `.env` via `VISION4RECOM_ITEM_MODEL`.

Run one item:

```bash
python scripts/build_item_profiles.py \
  --news data/processed/news.jsonl \
  --out data/agent/item_profiles.jsonl \
  --news-id N88753 \
  --save-trace
```

Run a small batch:

```bash
python scripts/build_item_profiles.py \
  --news data/processed/news.jsonl \
  --out data/agent/item_profiles.jsonl \
  --limit 10 \
  --resume
```

## User Agent

Implemented as a self-contained ReAct/tool-calling agent. It follows the MACRec pattern where user analysis can inspect item information, but item information is read from a prepared store instead of invoking another agent online.

Main files:

- `vision4recom/data/user_store.py`: loads users, item profiles, and computes user interest statistics.
- `vision4recom/tools/user_tools.py`: user profiling tools.
- `vision4recom/agents/user_agent.py`: ReAct-style user profile agent.
- `scripts/build_user_profiles.py`: batch user profile generation.

For reranking, use the impression-scoped mode instead of the aggregated user mode:

- `MindBehaviorStore` loads `behaviors.jsonl` and deliberately discards candidate impressions/labels.
- `UserAgent.profile_impression(impression_id)` creates tools bound to that one impression.
- `current_history` and `current_interest_stats` can only read that row's history.
- `current_history_item` rejects news IDs not present in that history.
- `scripts/build_impression_user_profiles.py` writes `impression_user_profiles.jsonl`.

Run a leakage-free sample:

```bash
python scripts/build_impression_user_profiles.py \
  --behaviors data/processed/behaviors.jsonl \
  --news data/processed/news.jsonl \
  --item-profiles data/agent/item_profiles.jsonl \
  --out data/agent/impression_user_profiles.jsonl \
  --limit 10 \
  --resume
```

Enabled tools:

- `user_history`: return recent history items, using generated item profiles when available and raw news metadata as fallback.
- `user_interest_stats`: return full-history category, subcategory, and entity counts.
- `item_profile`: inspect one generated item profile or fallback news info.

Important design decision:

- UserAgent does **not** synchronously call ItemAgent for missing item profiles.
- ItemAgent is treated as an offline/semioffline producer of `data/agent/item_profiles.jsonl`, analogous to MACRec's `item_attributes`.
- Missing item profiles should not block UserAgent; fallback to `news.jsonl` metadata.
- If higher coverage is needed, add a pipeline step to batch-generate missing item profiles before running UserAgent.

Output target:

- `data/agent/user_profiles.jsonl`
- optional traces: `data/agent/user_profile_traces.jsonl`

Default model:

- `gpt-4o`, configured by `.env` via `VISION4RECOM_USER_MODEL`, falling back to `VISION4RECOM_ITEM_MODEL`.

Run one user:

```bash
python scripts/build_user_profiles.py \
  --users data/processed/users.jsonl \
  --news data/processed/news.jsonl \
  --item-profiles data/agent/item_profiles.jsonl \
  --out data/agent/user_profiles.jsonl \
  --user-id U134050 \
  --save-trace
```

Run a small batch:

```bash
python scripts/build_user_profiles.py \
  --users data/processed/users.jsonl \
  --news data/processed/news.jsonl \
  --item-profiles data/agent/item_profiles.jsonl \
  --out data/agent/user_profiles.jsonl \
  --limit 10 \
  --resume
```

## Environment

`.env` exists at repo root and is loaded by profile-building scripts.

Expected variables:

```env
OPENAI_API_KEY=
OPENAI_API_BASE=
VISION4RECOM_ITEM_MODEL=gpt-4o
VISION4RECOM_USER_MODEL=gpt-4o
VISION4RECOM_RERANK_MODEL=gpt-4o
```

Do not commit real API keys. If adding git hygiene later, ignore `.env`, raw zips, processed data, generated agent outputs, and `venv/`.

## Timing Notes

Single-item timing measured on `N88753` with `gpt-4o`:

- Total profile generation: about 7-10 seconds.
- `MindNewsStore` load and indexing: about 0.83 seconds, once per batch.
- Tool execution is effectively negligible.
- Main cost is multiple LLM round trips.

Prompt size is not the current bottleneck. Measured prompt tokens were small:

- call 1: 371 prompt tokens
- call 2: 475 prompt tokens
- call 3: 673 prompt tokens

Best future speedup: reduce ReAct turns, for example by pre-running `news_info` before the first LLM call.

## Tests

Run:

```bash
python -m unittest discover -s tests -v
```

Current tests use fake providers and do not call external APIs.

## LLM Reranking

The first reranking implementation is a leakage-free listwise pipeline under
`vision4recom/rerank/`.

Data boundaries:

- The reranker receives an impression user profile plus label-free candidate profiles.
- Candidate labels remain in `behaviors.jsonl` and are loaded only by the evaluator.
- Candidate input order is deterministically shuffled from `seed + impression_id`.
- The output parser removes unknown/duplicate IDs and appends any omitted candidates.
- The first version supports 2-40 candidates per single LLM call by default.

Run a small reranking experiment after generating impression user profiles:

```bash
python scripts/run_llm_rerank.py \
  --behaviors data/processed/behaviors.jsonl \
  --news data/processed/news.jsonl \
  --item-profiles data/agent/item_profiles.jsonl \
  --user-profiles data/agent/impression_user_profiles.jsonl \
  --out data/rerank/llm_rankings.jsonl \
  --limit 200 \
  --max-candidates 40 \
  --seed 2027 \
  --resume
```

Generate only the candidate item profiles needed by that experiment:

```bash
python scripts/build_rerank_item_profiles.py \
  --behaviors data/processed/behaviors.jsonl \
  --news data/processed/news.jsonl \
  --user-profiles data/agent/impression_user_profiles.jsonl \
  --out data/agent/item_profiles.jsonl \
  --limit-impressions 200 \
  --max-candidates 40 \
  --resume
```

Use `--dry-run` first to see the selected impression and unique item counts without making
LLM calls.

Evaluate against MIND labels:

```bash
python scripts/evaluate_rerank.py \
  --behaviors data/processed/behaviors.jsonl \
  --rankings data/rerank/llm_rankings.jsonl \
  --out data/rerank/evaluation.json
```

Reported metrics are AUC, MRR, nDCG@5, nDCG@10, Hit@1, and mean positive rank.
The report also includes shuffled-input and original-MIND-order baselines, parse status,
latency, and token usage.

### Visual reranking feasibility path

The GPT-4o visual baseline renders the same label-free candidate profiles into one compact
PNG board per impression while keeping the user profile as text. It is separate from the
existing text reranker so both can be evaluated on identical impression IDs.

Render boards without API calls first:

```bash
python scripts/run_visual_rerank.py \
  --behaviors data/processed/behaviors.jsonl \
  --news data/processed/news.jsonl \
  --item-profiles data/agent/item_profiles.jsonl \
  --user-profiles data/agent/impression_user_profiles.jsonl \
  --limit 10 \
  --render-only
```

Run GPT-4o visual reranking:

```bash
python scripts/run_visual_rerank.py \
  --out data/rerank/visual_rankings.jsonl \
  --board-dir data/rerank/candidate_boards \
  --model gpt-4o \
  --font-size 16 \
  --columns 3 \
  --max-profile-lines 8 \
  --image-detail high \
  --limit 200 \
  --resume
```

Candidate boards contain no labels or outcomes. Default rendering is fixed at 1400 pixels wide,
16-pixel text, two row-aligned grid columns, and at most 14 pixel-wrapped profile lines per
candidate. Adaptive width is disabled by default. The visual
model returns only a one-based index permutation such as `{"ranking":[3,1,2]}`; code maps
indices back to news IDs. Results record board dimensions, render settings, latency, parsing
status, repair diagnostics, and provider usage. Existing experiment outputs are rejected unless
`--resume` or `--overwrite` is explicitly selected.

Candidate boards support `grid` and `balanced_columns` layouts. `grid` preserves the historical
row-aligned layout. `balanced_columns` requires two columns, wraps text using actual rendered
pixel widths, places continuous index ranges in independently flowing columns, and chooses the
split that minimizes height and column imbalance. Add `--adaptive-board-width
--min-board-width 1000` to minimize image area up to `--board-width` while retaining at least
98% of the visible text from the widest variant. Result metadata records the chosen width,
column split/heights, alignment waste, and text-width utilization.

Build a deterministic fixed-candidate evaluation file with one positive and 20 negatives
per impression before comparing text and visual rerankers:

```bash
python scripts/build_fixed_candidate_eval.py \
  --impression-id 2 --impression-id 5 --impression-id 6 \
  --impression-id 8 --impression-id 10 \
  --out data/processed/behaviors_fixed_1pos_20neg.jsonl \
  --overwrite
```

Sampling uses `seed + impression_id`, selects candidates only from the same original
impression, and fails by default if a requested impression lacks one positive or 20 negatives.

Prepare a larger reproducible fixed-candidate experiment, including ID lists, profile coverage,
missing-profile worklists, source/output hashes, and a manifest:

```bash
python scripts/prepare_fixed_eval_experiment.py \
  --sample-size 100 \
  --negatives 10 \
  --seed 2027 \
  --output-dir data/experiments/fixed_1pos10neg_100 \
  --overwrite
```

The prepared 2027-seed sample contains 100 impressions and exactly 11 candidates per row.
Its manifest is `data/experiments/fixed_1pos10neg_100/manifest.json`. Before reranking,
candidate ItemAgent coverage and impression UserAgent coverage must reach 100%. History item
profiles are tracked separately because generating every history profile is optional and costly;
if they are not generated, use a dedicated empty ItemProfileStore for all user-profile generation
so the raw-news fallback policy is consistent across impressions.

## Development Conventions

- Keep the project self-contained inside `vision4recom`; do not depend on sibling repository modules.
- Use natural-language profiles as the core agent output. JSONL is only the storage wrapper.
- Prefer small, deterministic preprocessing steps before LLM calls.
- Use tests with fake providers for agent loop behavior.
- When changing architecture, data boundaries, or runtime commands, update this file.
