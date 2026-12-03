This repository is a personal AI system designed to represent how I think, communicate, and work.

The goal is to finetune an open model and combine it with RAG so it can reflect my reasoning style, project experience, technical background, and professional judgment.

My hope is that recruiters and collaborators can interact with the system directly to better understand who I am, what I have built, and how I approach problems. Instead of relying only on a resume or making assumptions, they can ask the AI questions and receive answers grounded in specific facts about my work while still reflecting my voice and perspective.  


## Where this project is at  

v003 is currently deployed and operational on my github pages. Try it out: https://stefanind.github.io/

The chat core now routes between RAG and direct answers. RunPod, FastAPI, and
evaluation share one workflow and model loader. An unrecognized routing label
uses RAG. See [the chat-core contract and checks](docs/chat_core.md).

## v003 specs

Updated data, more SFT examples, and more RAG knowledge.  

Added agentic routing to intelligently decide when to use RAG vs no RAG. 

## v002 specs  

SFT examples: added another 150 to hit 300. Based on past eval, needed to have more recruiter-facing questions and project-based questions.  

Eval set: improved questions to target the new data. Added required points and failure modes.

RAG: Chunks include headings now and by markdown sections. New retrieval gets more candidates and applies a small lexical boost to keywords to ensure short factual questions get the right content. Now is called during run_eval.py.

Added CI/CD via Github Actions for CI and RunPod Serverless for CD.

Changed from 0.2 val set to 0.1 because training data is precious and hard to make.

## v001 specs

150 sft examples:  worldview, personal, scenario, ai, career, books  

eval set: 50 samples focused on targetting the sft data  

RAG: Super basic. Split files by char count. Chunks only have source + chunk_id + text. Retrieval is pure embedding similarity over top_k. Not aligned w/ eval and production.  