# ollama-mcp

Python MCP server that exposes local Ollama models as orchestratable workers for Claude.

`ollama-mcp` gives you two modes:

- Work Mode: run a prompt on a specific local model or route prompts with rules.
- Learn Mode: compare multiple models, score outcomes, and persist eval history in SQLite.

This repository is fully local-first: no external DB, no cloud control plane.

## Why This Exists

Running Ollama locally is easy. Choosing the right model per task over time is harder.

`ollama-mcp` adds a structured loop:

1. Execute prompts on one or many local models.
2. Capture outcomes and scores.
3. Learn per-task model strengths.
4. Suggest or apply routing updates.

## What Is Implemented

The current codebase includes:

- MCP server over stdio transport.
- Tool auto-discovery and registry-driven dispatch.
- Ollama client with consistent error translation.
- Untrusted output envelope for all model responses.
- Routing config with schema validation and atomic writes.
- SQLite eval storage + migrations + routing history.
- Full test suite with mocked Ollama HTTP calls.

## Architecture

```text
Claude Code (MCP client)
	-> stdio
ollama-mcp (this server)
	-> tools/* handlers (input validation, orchestration)
	-> storage/evals_repo.py (all SQL)
	-> client.py (all Ollama HTTP)
Ollama REST API (default: http://localhost:11434)
	-> local models
```

Important runtime boundaries:

- stdout is reserved for MCP protocol messages.
- logs are emitted to stderr as structured JSON.
- model output is always returned as untrusted content.

## MCP Tool Surface

### Discovery

- `list_models`
	- Lists local Ollama models with name, digest, family, size, modified timestamp.
- `health`
	- Reports Ollama reachability and local data-dir writability.

### Work Mode

- `run`
	- Input: `model`, `prompt`, optional `timeout_ms`.
	- Output: wrapped model response, duration, status.
- `route`
	- Input: `prompt`, optional `task_type`, optional `tier`, optional `timeout_ms`.
	- Uses routing config (`rules`, `tier_overrides`, `default`).
	- Falls back to default model when needed.

### Learn Mode

- `compare`
	- Input: `prompt`, `models`, optional `task_type`, `timeout_ms`, `max_concurrency`, `tags`.
	- Returns per-model partial-success results plus `eval_id`.
- `score_comparison`
	- Persists Claude-provided scores for a prior `compare` eval.
- `judge_with_model`
	- Autonomous variant: compares models, asks a judge model to score, logs result.

### Knowledge Base

- `log_eval`
	- Manual insertion of a fully-scored eval row.
- `delete_eval`
	- Hard-delete eval rows.
- `export_evals`
	- Export JSONL or CSV under `DATA_DIR/exports`.
- `get_model_insights`
	- Aggregates win rates and `best_at` task categories.
- `classify_prompt`
	- Heuristic task-type classification with confidence and alternatives.

### Routing Management

- `get_routing_config`
- `update_routing_rule`
- `suggest_routing_updates`
- `reset_routing`

## Security and Trust Model

Local model output is treated as untrusted input.

Every model response is wrapped in:

```xml
<ollama_output model="..." untrusted="true">...</ollama_output>
```

The closing tag is escaped inside payload text to reduce injection risk.

Path hardening is enforced for runtime data files:

- all runtime files must resolve under `DATA_DIR`.
- symlinks that escape `DATA_DIR` are rejected.
- created data files use `0600` permissions.

## Error Contract

Tools return either success payloads or:

```json
{ "error": { "code": "...", "message": "...", "retryable": true } }
```

Error codes:

- `OLLAMA_UNREACHABLE`
- `MODEL_NOT_FOUND`
- `MODEL_TIMEOUT`
- `INVALID_INPUT`
- `DB_ERROR`

## Runtime Data Model

SQLite database stores:

- `evals`
	- prompt, prompt hash, model list, task type, tags, winner, criteria, scores, judge model, notes.
- `routing_history`
	- append-only history of routing-rule changes.
- `schema_version`
	- migration tracking.

Migrations run automatically on startup.

## Requirements

- Python 3.11+
- `uv`
- Local Ollama instance running with desired models pulled

## Quick Start

### 1. Install dependencies

```bash
task setup
```

### 2. Start Ollama

```bash
ollama serve
```

Pull at least one model if needed:

```bash
ollama pull qwen3-coder:30b
```

### 3. Run the MCP server

```bash
task
```

For debug logs:

```bash
task debug
```

### 4. Connect from an MCP client

Use command-based stdio startup:

```json
{
	"command": "uv",
	"args": ["run", "python", "-m", "ollama_mcp"]
}
```

## Configuration

Environment variables:

| Variable | Default | Description |
| --- | --- | --- |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama API base URL |
| `DATA_DIR` | `~/.ollama-mcp` | Root for DB, exports, and runtime config |
| `DB_PATH` | `evals.db` | Database file under `DATA_DIR` |
| `ROUTING_CONFIG` | `routing.json` | Routing file under `DATA_DIR` |
| `OLLAMA_TIMEOUT_MS` | `120000` | Default per-call timeout |
| `MAX_COMPARE_CONCURRENCY` | `1` | Compare fan-out concurrency |
| `LOG_LEVEL` | `info` | `debug`, `info`, `warn`, `error` |

Notes:

- `DB_PATH` and `ROUTING_CONFIG` are treated as filenames or relative paths resolved under `DATA_DIR`.
- routing config is schema-validated and written atomically.

## Default Routing

Bundled defaults, seeded from a Claude-judged local benchmark of the installed fleet (see `tools/opencode-bench` in the dotenv repo — qwen3-coder won code/search, deepseek-r1 won planning, gemma4 won review/commit prose, qwen3:8b is the fast/small pick):

```json
{
	"rules": {
		"code": "qwen3-coder:30b",
		"reasoning": "deepseek-r1:32b",
		"explanation": "gemma4:26b",
		"summary": "gemma4:26b",
		"translation": "gemma4:26b",
		"extraction": "qwen3:8b",
		"general": "qwen3-coder:30b",
		"other": "qwen3-coder:30b"
	},
	"tier_overrides": {
		"fast": "qwen3:8b"
	},
	"default": "qwen3-coder:30b"
}
```

`devstral-small-2:24b` (an agentic-fix specialist) has no matching task type; add it per-task via `update_routing_rule` if useful.

`get_routing_config` and `health` report configured models that aren't currently pulled (`missing_models` / `routing_models_missing`); `update_routing_rule` returns a non-blocking `warning` when the new model isn't installed. Existing `${DATA_DIR}/routing.json` files are never overwritten — defaults apply only on first run or `reset_routing`.

## Development

Main tasks:

```bash
task fmt
task lint
task typecheck
task test
task check
```

Useful focused runs:

```bash
task test:one -- -k "runner"
task test:rerun
task logs
```

## Project Layout

```text
src/ollama_mcp/
	server.py              # MCP server and dispatch
	client.py              # Ollama HTTP client
	envelope.py            # untrusted output wrapper
	errors.py              # unified error envelope
	paths.py               # DATA_DIR hardening helpers
	tools/
		discovery.py         # list_models, health
		runner.py            # run
		compare.py           # compare
		judge.py             # score_comparison, judge_with_model
		knowledge.py         # eval logging/export/insights/classification
		routing.py           # route + routing config management
	storage/
		db.py                # connection + migration runner
		evals_repo.py        # SQL repository layer
		migrations/
```

## Example Learn Loop

1. Call `compare` for a prompt and candidate models.
2. Score via `score_comparison` (Claude-as-judge) or call `judge_with_model`.
3. Review `get_model_insights`.
4. Generate proposals with `suggest_routing_updates`.
5. Apply selected changes with `update_routing_rule`.

## Testing Strategy

- `pytest` + `pytest-asyncio`
- `respx` mocks all Ollama HTTP interactions in tests
- no real Ollama dependency in CI test execution

## Troubleshooting

- `OLLAMA_UNREACHABLE`
	- confirm `ollama serve` is running and `OLLAMA_HOST` is correct.
- `MODEL_NOT_FOUND`
	- pull the model locally, for example `ollama pull qwen3-coder:30b`.
- `MODEL_TIMEOUT`
	- increase `timeout_ms` per call or `OLLAMA_TIMEOUT_MS`.
- Routing config validation errors
	- inspect `routing.json` shape against `routing.schema.json`.
- DB/path errors
	- ensure `DATA_DIR` is writable and no symlink escapes are used.

## Contributing

Before pushing changes:

```bash
task check
```

This repository uses:

- `ruff` for linting and formatting
- `mypy --strict`
- `pytest`

## License

Add your preferred license file and reference it here.
