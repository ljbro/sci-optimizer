# Workspace

This directory stores proposer-visible CMPhysBench optimization materials. Private controller logs, Codex sessions, validation/test datasets, validation runs, and full validation-gate analysis live under `private_workspace/` at the repository root.

- `best/`: accepted best code. With the validation monitor enabled, the loop controller updates it only when a candidate improves the official training `SEED` objective.
- `runs/`: immutable run records created by `tools/run_once.py`.
- `public_context/current/`: regenerated proposer-visible evidence pack for the current round. Proposer prompts start from this directory instead of receiving large inline JSON context.
- `versions/`: optional iteration snapshots, patches, and notes.
- `datasets/`: proposer-visible training split files only. The default config evaluates optimization runs on `workspace/datasets/train.json`.
- `tools/`: orchestration scripts.

Outside this directory:

- `private_workspace/datasets/`: validation/test split files and split id metadata.
- `private_workspace/private_eval/`: validation-monitor runs and aggregate summaries.
- `private_workspace/loops/`: controller loop manifests, candidates, proposal gates, and step logs.
- `private_workspace/codex_sessions/`: Codex prompt/session logs.
- `private_workspace/run_analysis/`: full verifier/internal change-evaluation analysis.

Each run contains a code snapshot, input dataset snapshot, predictions, per-item traces, logs, and a manifest. API keys are read from `api_key.json` but are never written into run artifacts.

The default optimization loop is split-aware:

- Proposer and implementation prompts may inspect `workspace/datasets/train.json` and training-run traces under `workspace/runs/`.
- The proposer starts from `workspace/public_context/current/README.md`, which links the objective summary, compact run index, recent public change history, mechanism-family history, local resource map, and artifact map.
- `family_history.json` summarizes recent mechanism families and cooldowns so the proposer/verifier can avoid repeatedly spending rounds on low-ceiling variants of failed directions.
- They must not inspect validation/test datasets, validation/test summaries, raw validation/test traces, predictions, answers, or private validation artifacts.
- The verifier may use `private_workspace/private_eval/validation_summary.json` as aggregate held-out feedback. It must not copy exact validation metrics or topic-level validation values into the decision returned to the proposer.
- Verifier-only validation fields are redacted from proposer/implementation prompts and `workspace/state.json`. Exact validation summaries stay under `private_workspace/private_eval/`.
- Verifier decisions are sanitized before the implementation phase so exact private validation metrics are not passed back to the proposer if the verifier accidentally includes them.
- Candidate promotion is controlled by a training `SEED` gate: official training `SEED` must improve by the configured margin, while training `ACC` and prediction completeness stay within configured guardrails. Full private validation is still run every round and recorded as monitor-only generalization evidence for the verifier and user.
- Public candidate analysis is written under `workspace/runs/<run_id>/analysis/` after the training gate and validation monitor. Full verifier/internal analysis is written under `private_workspace/run_analysis/<run_id>/`. Only `change_evaluation_public.json`, `score_delta_public.md`, and the safe `change_manifest.json` are kept in `workspace/runs/<run_id>/analysis/`.
- When the verifier accepts a proposal, the implementation stage must write `{candidate_dir}/change_manifest.json` with `schema_version: "change_manifest.v1"`. The controller copies it into the run analysis directory so later iterations can compare predicted intent with measured effect.

Backfill standard analysis files for old completed candidates without running API calls or evaluation:

```bash
python workspace/tools/iterate.py --backfill-change-evaluations
```

Use `--overwrite-change-evaluations` only when intentionally regenerating existing analysis files from current manifests and private aggregate summaries.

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
By default, `run_once.py` fails fast before official evaluation if
`predictions.jsonl` has missing rows, duplicate indices, empty `llm_answer`
values, or fewer than `k` non-empty answers. This is controlled by
`fail_on_incomplete_predictions` in `workspace/config.json`.

Run inference and immediately evaluate the new run:

```bash
python workspace/tools/run_once.py --eval
```

`wake_codex.py` is a low-level helper. It requires an isolated candidate directory;
the normal loop creates one under `private_workspace/loops/<loop_id>/candidates/`.

```bash
python workspace/tools/wake_codex.py --candidate-dir private_workspace/loops/<loop_id>/candidates/round_001
```

Preview the full prompt and command without invoking Codex:

```bash
python workspace/tools/wake_codex.py --candidate-dir private_workspace/loops/<loop_id>/candidates/round_001 --dry-run
```

Each wake session is recorded under `private_workspace/codex_sessions/` with the prompt
log, stdout/stderr logs, last Codex message, and a pre-edit snapshot of the
candidate code directory. Verifier sessions redact private validation content
from the stored prompt while still sending it to the verifier at runtime.
