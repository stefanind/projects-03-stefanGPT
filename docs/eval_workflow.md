# Qualitative Eval Workflow

Eval is a human review step. It records evidence for your judgment; it does not automatically pass or fail a model.

## Run Eval

After training a model:

```powershell
python scripts\run_eval.py outputs\v002-qwen-stefan-lora evals\results_v002_routed.jsonl evals\scores_v002_routed.csv
```

This writes:

- `evals/results_v002_routed.jsonl`: generated answers and selected routes
- `evals/scores_v002_routed.csv`: manual score sheet to fill in
- `evals/summary_v002_routed.json`: qualitative review template, prompts, and route counts

Existing output artifacts are never overwritten. Use fresh filenames for each
run. To measure route selection, add `--questions evals/routing_questions.jsonl`
and use different output filenames; that dataset includes expected routes. See
[the chat-core workflow](chat_core.md) for the full command and failure contract.

## Review

Fill in `scores_v002_routed.csv`, then update `summary_v002_routed.json`:

```json
{
  "decision": "promote_to_staging",
  "summary": "Better recruiter-facing project answers; still slightly verbose.",
  "notes": "Watch for hallucinated personal details in career questions."
}
```

Use your own qualitative judgment. Promotion still happens separately by changing `deployment/staging_model.json` or `deployment/production_model.json` in a PR.
