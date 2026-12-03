# Routed chat core

For an explanation of the Python syntax, start with the
[beginner walkthrough](chat_core_walkthrough.md).

RunPod, FastAPI, and evaluation call `backend.chat.answer_chat()`. The entry
points validate requests and serialize responses; model loading and generation
live in `backend.inference`. No model is downloaded or loaded at import time.

## Workflow

1. Requests that explicitly ask for documented personal evidence go straight to
   `RAG`, including requests that combine a general explanation with Stefan's
   own results. For other requests, the Qwen base model classifies the question
   with greedy decoding, at most eight new tokens, and the persona adapter
   disabled. An unrecognized label logs a warning and uses `RAG`.
2. `RAG` adds the existing top-four retrieved chunks. `DIRECT` skips retrieval
   entirely. Both use the same first-person system prompt.
3. Qwen generates the answer with the Stefan adapter enabled. The response
   includes `answer`, `route`, `model_name`, `adapter_dir`, and `deployment_env`.

Questions requiring documented personal facts, project results, or previously
expressed views use RAG, including mixed requests and unknown personal facts.
General explanations, greetings, supplied-text edits, and hypothetical reasoning
use DIRECT. The evidence check treats text supplied after a rewrite or summary
instruction as material for the task. The model receives the full request and
is instructed to use RAG when it is unsure whether personal evidence is needed.

The controller makes at most one model routing call and one answer call.
A lock protects shared inference and PEFT adapter state
across concurrent requests. RAG resources are initialized once and published
only after the index and chunk counts agree.

## Request and failure contract

```json
{"message": "What did you contribute to PyTorch?", "max_new_tokens": 350,
 "temperature": 0.7, "top_p": 0.9}
```

`message` is required and must be a nonempty string after trimming. Optional
generation settings have explicit defaults: tokens 1–1000, temperature 0–2, and
top_p greater than zero and at most one. Unknown fields, non-finite values,
numeric strings, the old `prompt` alias, and explicit null settings are rejected.
Values are never clamped or silently coerced.

Empty model answers, retrieval corruption, and inference errors propagate.
FastAPI reports input-validation errors as HTTP 422 and
unexpected failures as HTTP 500. RunPod receives exceptions so its SDK can mark
the job failed, instead of returning an error inside a successful job payload.
Internal invariants use assertions; run Python without `-O`.

Missing personal evidence is a content limitation: the answer must acknowledge
it. It does not trigger another route or conceal a retrieval exception.

## Verification

CPU-only controller and interface tests require FastAPI, Pydantic, and HTTPX:

```powershell
python -m pip install "fastapi>=0.115.0,<0.116" "httpx>=0.27,<1"
python -m unittest discover -s tests -v
```

The tests use fake generation; they do not establish the real model's routing
accuracy. `evals/routing_questions.jsonl` contains 40 labeled cases, including
mixed requests, missing personal facts, and instructions attempting to override
the router. On a CUDA instance, run the actual shared workflow:

```powershell
python scripts/run_eval.py outputs/v002-qwen-stefan-lora evals/results_v002_routing.jsonl evals/scores_v002_routing.csv --questions evals/routing_questions.jsonl
```

Results and score sheets record actual and expected routes. The summary records
the prompts, route counts, and labeled/correct counts alongside generation
settings. Review answer grounding and voice as well as routing. Existing output
artifacts cause an assertion; choose fresh filenames for each evaluation run.

RunPod keeps its existing Docker entry point. The alternate HTTP entry point is
`uvicorn backend.app:app`; it runs the same local CUDA inference workflow rather
than proxying requests to RunPod.
