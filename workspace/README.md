# Workspace

This directory stores iterative CMPhysBench optimization runs.

- `current/`: the mutable candidate code Codex edits between runs.
- `runs/`: immutable run records created by `tools/run_once.py`.
- `versions/`: optional iteration snapshots, patches, and notes.
- `datasets/`: optional train/dev splits. The default config currently uses the root `CMPhysBench/CMPhysBench.json`.
- `tools/`: orchestration scripts.

Each run contains a code snapshot, input dataset snapshot, predictions, per-item traces, logs, and a manifest. API keys are read from `api_key.json` but are never written into run artifacts.

Run one inference pass:

```bash
python workspace/tools/run_once.py
```

Run a small API smoke test:

```bash
python workspace/tools/run_once.py --limit 1
```

Evaluate the latest completed run with the official CMPhysBench API:

```bash
python workspace/tools/eval_once.py
```

Evaluate a specific run:

```bash
python workspace/tools/eval_once.py --run-id run_000004
```

`eval_once.py` wraps the root `official_eval.py` and writes official evaluation artifacts into that run's `eval/` directory.
It also writes a clear structured score file:

```text
workspace/runs/<run_id>/eval/metrics.json
```

The top-level score fields are `seed` and `acc`, and the same values are copied
into `workspace/runs/<run_id>/manifest.json` under `official_eval.metrics`.

Run inference and immediately evaluate the new run:

```bash
python workspace/tools/run_once.py --eval
```

Wake Codex to improve `workspace/current` using the prompt text in
`workspace/prompts/optimize_current.txt`:

```bash
python workspace/tools/wake_codex.py
```

Preview the full prompt and command without invoking Codex:

```bash
python workspace/tools/wake_codex.py --dry-run
```

Each wake session is recorded under `workspace/codex_sessions/` with the exact
prompt, stdout/stderr logs, last Codex message, and a pre-edit snapshot of
`workspace/current`.
