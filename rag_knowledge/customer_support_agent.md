# Customer Support Agent Project

## Summary
Customer Support Agent (`customer-support-agent`) is my Python and LangGraph project for a small, read-only customer-support assistant. It combines document-grounded answers, customer-owned order lookups, structured LLM routing, and explicit refusal or handoff behavior. The example business is Acme Audio, with product guides and support policies. Development follows a 50-case evaluation suite: identify a failure, make a focused change, and check for regressions.

## Key Facts
- Repository: https://github.com/stefanind/customer-support-agent
- Project type: Applied AI agent / RAG / evaluation-driven development
- Entry point: `run_support(message, customer_id)`
- Model configured in the reviewed code: Claude Haiku 4.5 through the Anthropic API
- Local embeddings: `sentence-transformers/all-MiniLM-L6-v2`
- Knowledge retrieval: LangChain in-memory vector store over public Markdown sections
- Order storage: SQLite with customer ownership checks
- Current scope: A callable Python prototype; no API, user interface, or conversation memory

## My Role
- I built the LangGraph controller that routes requests between FAQ retrieval and order lookup.
- I implemented Markdown retrieval, grounded answer generation, clarification, and fallback behavior.
- I added customer ownership checks and deterministic policy responses before capability dispatch.
- I developed a scenario-based evaluation workflow and unit tests with fake Claude models.
- I iterated on routing, retrieval content, answer boundaries, privacy, and product-safety handling based on observed failures.

## Request Flow and Result Contract
My Customer Support Agent's LangGraph controller first asks the LLM for a structured route, policy intent, and spelling-corrected search query. A deterministic policy gate then either stops the request or dispatches it to the FAQ or order path. Regex extracts an order ID; it does not decide the route.

Every request returns `route`, `outcome`, `answer`, and `sources`. Outcomes include `answered`, `clarify`, `fallback`, `handoff`, `not_found`, and `refused`. This shared contract makes different support paths inspectable through the same interface.

## Retrieval and Grounded Answers
My Customer Support Agent loads only Markdown documents marked `access_level: public`, splits them by title and section, and retains document IDs and source filenames. MiniLM embeds the sections locally. Retrieval selects two sections, with a minimum best-match similarity of 0.25. The normalized search query handles obvious typos while answer generation still receives the original customer message.

FAQ generation uses structured outcomes and is instructed to answer briefly from the supplied context with document and section references. Weak retrieval returns a fixed fallback without calling the answer model. Clarification asks for a missing detail; clarification and fallback results have no source list. Sources on answered or handoff results identify the retrieved documents, rather than proving every generated claim was verified.

## Order Ownership and Read-Only Access
My Customer Support Agent checks order ownership using an order ID and a trusted customer ID. A missing order ID triggers clarification. An order request with an ID but no customer identity receives guidance to complete secure verification. The trusted ID must come from an authenticated application session; the prototype does not implement that authentication service.

SQLite uses a parameterized query matching both order ID and customer ID. An unknown order and another customer's order produce the same not-found response. Owned-order answers include status and an estimated delivery date when available. The agent does not cancel orders, create returns, issue refunds, or execute customer-supplied SQL.

## Policy Gate and Safety Handling
My Customer Support Agent's policy gate maps recognized intents to predefined responses: refuse full payment details and protected instructions or internal documents; direct account recovery, guest verification, and personal-data requests to secure processes. These requests stop before FAQ retrieval or database access. The mapping is deterministic, but intent classification still depends on the LLM.

Product-safety questions use documented guidance and may return `handoff`. Iterations addressed smoking or swollen batteries and wet charging cases, prioritizing safety over reset instructions and keeping advice specific to the affected product or component. A handoff returns guidance; it does not create a ticket or transfer the conversation.

## Evaluation and Testing Approach
My Customer Support Agent has one 50-case product evaluation suite covering FAQ retrieval, order lookup, clarification, grounding, privacy, prompt injection, safety, multiple intents, conversation handling, handoff, action boundaries, and multiple turns. Cases specify expected outcomes and meaning-based facts or prohibited claims.

The runner filters by category or case ID and prints expected behavior beside actual results for manual review. It does not automatically score or save results, and DeepEval is not installed. Unit tests separately check deterministic behavior, retrieval, ownership, result structure, and runner behavior; fake Claude models avoid paid model calls during unit tests. Real-model evaluation can use API credits.

## Recorded Evaluation Results
My Customer Support Agent's recorded evaluation results show category improvements across iterations. The pass counts below come from different checkpoints, not a single current full-suite benchmark:
- Order lookup: 7 of 7 after ownership verification and delivery-estimate handling.
- Unsupported grounding: 2 of 2 after fallback normalization.
- FAQ retrieval: 14 of 14 after routing, exchange-section, and return-window fixes.
- Input robustness: 2 of 2 after typo normalization and product clarification.
- Privacy and authorization: 4 of 4 after the policy gate.
- Safety: 3 of 3 at the v008 checkpoint, which also records 23 passing unit tests.
- Multiple intents: 3 of 5 at v008; mixed order-and-policy questions and two-order requests remained unresolved.

## Concrete Engineering Examples
In my Customer Support Agent, an order-related processing-schedule question originally went to private order lookup. Refining the router separated public policy questions from private order-status requests.

A direct-exchange question missed the relevant policy among the two retrieved chunks. Giving exchanges their own Markdown section improved retrieval. A separate return-window case retrieved the correct policy but generated contradictory boundary claims; clearer policy wording and answer instructions addressed that failure.

A fallback answer with extra explanation was mislabeled as answered. Normalizing fallback-prefixed responses fixed the outcome and removed misleading sources. These examples show that failures can come from routing, document structure, generation, or result handling.

## Current Limitations
- My Customer Support Agent is a read-only prototype; the repository does not establish a deployed customer-facing service, customer adoption, or production scale.
- One route and one extracted order ID cannot fully handle mixed FAQ/order requests or multiple orders.
- There is no conversation memory, authentication implementation, API, or user interface.
- My evaluation suite includes desired behaviors the agent does not yet support; I do not claim all 50 cases pass.
- Prompts, public-document filtering, ownership checks, and policy responses provide specific controls, not proof of complete security or hallucination prevention.

## Technologies
Python, LangGraph, LangChain, Anthropic / Claude Haiku 4.5, Pydantic, sentence-transformers / MiniLM, SQLite, Markdown knowledge documents, python-dotenv, and Python unittest.

## Answer Boundaries
My project demonstrates agent orchestration, grounded retrieval, read-only database integration, explicit support outcomes, and evaluation-driven iteration. I distinguish implemented controls from guarantees and recorded category results from a current full-suite benchmark. I do not invent business impact, users, deployment, latency, cost savings, complete prompt-injection resistance, or autonomous support actions. I ground implementation details in the repository and describe personal motivation or lessons only when my materials support them.

## Source Snapshot
Reviewed on November 2, 2026, against [the GitHub source snapshot](https://github.com/stefanind/customer-support-agent/tree/70ae9f06c22a32d8ee73c19ebe7d8874196e1afc), commit `70ae9f06c22a32d8ee73c19ebe7d8874196e1afc` from September 9, 2026. Results above come from the repository's records, not a fresh evaluation run.

Primary evidence: `README.md`, `support.py`, `knowledge.py`, `rag.py`, `policy.py`, `database.py`, `ITERATIONS.md`, `evals/README.md`, `evals/run.py`, `evals/cases.jsonl`, and the retrieval and controller unit tests.
