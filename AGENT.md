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

## Development Conventions

- Keep the project self-contained inside `vision4recom`; do not depend on sibling repository modules.
- Use natural-language profiles as the core agent output. JSONL is only the storage wrapper.
- Prefer small, deterministic preprocessing steps before LLM calls.
- Use tests with fake providers for agent loop behavior.
- When changing architecture, data boundaries, or runtime commands, update this file.
