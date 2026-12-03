This repository is a personal AI system designed to represent how I think, communicate, and work.

The goal is to finetune an open model and combine it with RAG so it can reflect my reasoning style, project experience, technical background, and professional judgment.

My hope is that recruiters and collaborators can interact with the system directly to better understand who I am, what I have built, and how I approach problems. Instead of relying only on a resume or making assumptions, they can ask the AI questions and receive answers grounded in specific facts about my work while still reflecting my voice and perspective.  


## Where this project is at  

v002 is currently deployed and operational on my github pages. Try it out: https://stefanind.github.io/

Later on I will add more robust evaluation.

The chat core now routes between RAG and direct answers. RunPod, FastAPI, and
evaluation share one workflow and model loader. An unrecognized routing label
uses RAG. See [the chat-core contract and checks](docs/chat_core.md).


## v001 specs

150 sft examples:  worldview, personal, scenario, ai, career, books  

eval set: 50 samples focused on targetting the sft data  

RAG: Super basic. Split files by char count. Chunks only have source + chunk_id + text. Retrieval is pure embedding similarity over top_k. Not aligned w/ eval and production.  

## v002 specs  

SFT examples: added another 150 to hit 300. Based on past eval, needed to have more recruiter-facing questions and project-based questions.  

Eval set: improved questions to target the new data. Added required points and failure modes.

RAG: Chunks include headings now and by markdown sections. New retrieval gets more candidates and applies a small lexical boost to keywords to ensure short factual questions get the right content. Now is called during run_eval.py.

Added CI/CD via Github Actions for CI and RunPod Serverless for CD.

Changed from 0.2 val set to 0.1 because training data is precious and hard to make.

## v003 training and evaluation on a RunPod GPU pod

Use a CUDA pod with BF16 support and a checkout that includes `data/v003`,
`configs/qwen_lora_v003.json`, the routed backend, and the rebuilt `rag_index`.
Install the pinned dependencies into the pod's Python environment.

```bash
python -m pip install -r requirements.txt 'httpx>=0.27,<1'
python -m unittest discover -s tests -v
python scripts/validate_jsonl.py v003
python scripts/check_token_lengths.py v003
python scripts/train_qlora.py configs/qwen_lora_v003.json
```

Training saves the adapter and tokenizer under `outputs/v003-qwen-stefan-lora`.
Evaluate that directory on the same pod using fresh result filenames.

```bash
python scripts/run_eval.py outputs/v003-qwen-stefan-lora evals/results_v003_routing.jsonl evals/scores_v003_routing.csv --questions evals/routing_questions.jsonl
python scripts/run_eval.py outputs/v003-qwen-stefan-lora evals/results_v003_routed.jsonl evals/scores_v003_routed.csv
```

These pod evaluations load the local adapter directory. A separate RunPod
Serverless staging test uses a worker image containing the routed backend and
RAG index, with `DEPLOYMENT_ENV=staging` selecting a manifest that points at
the published v003 adapter. The production manifest currently selects v002.
