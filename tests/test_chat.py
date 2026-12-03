import json
import shutil
import sys
import unittest
from contextlib import contextmanager, nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.app import app
from backend.chat import ChatRequest, answer_chat, route_message
from backend.config import ADAPTER_DIR, SYSTEM_PROMPT
from backend.handler import handler
from backend.inference import _generation_lock, generate_text
from backend import rag
from scripts import run_eval


@contextmanager
def evaluation_directory():
    root = run_eval.ROOT / f".test-eval-{uuid4().hex}"
    root.mkdir()
    try:
        yield root
    finally:
        assert root.resolve().parent == run_eval.ROOT
        shutil.rmtree(root)


class ChatTests(unittest.TestCase):
    def test_routes_select_context_and_preserve_the_persona(self):
        for route in ("RAG", "DIRECT"):
            with self.subTest(route=route), patch("backend.chat.build_rag_messages") as rag:
                rag.return_value = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": "Evidence: my project results"},
                ]
                generate = Mock(side_effect=[route, "I can explain my reasoning."])
                result = answer_chat(
                    ChatRequest(message="  Explain this.  ", temperature=0),
                    adapter_dir="test-adapter", generate=generate,
                )
                routing, answering = generate.call_args_list
                self.assertFalse(routing.kwargs["use_adapter"])
                self.assertEqual(routing.kwargs["temperature"], 0)
                self.assertTrue(answering.kwargs["use_adapter"])
                self.assertEqual(answering.kwargs["adapter_dir"], "test-adapter")
                self.assertEqual(answering.args[0][0]["content"], SYSTEM_PROMPT)
                self.assertEqual(result.route, route)
                self.assertEqual(result.adapter_dir, "test-adapter")
                if route == "RAG":
                    rag.assert_called_once_with("Explain this.", SYSTEM_PROMPT, top_k=4)
                    self.assertEqual(answering.args[0], rag.return_value)
                else:
                    rag.assert_not_called()
                    self.assertEqual(answering.args[0][-1]["content"], "Explain this.")

    def test_malformed_router_output_uses_retrieval_and_answers(self):
        for output in ("", None, "DIRECT because it is general", '{"route":"DIRECT"}'):
            with self.subTest(output=output), patch("backend.chat.build_rag_messages") as rag:
                rag.return_value = [{"role": "user", "content": "Retrieved evidence"}]
                generate = Mock(side_effect=[output, "An answer with evidence."])
                with self.assertLogs("backend.chat", level="WARNING"):
                    result = answer_chat(ChatRequest(message="Explain this."), generate=generate)
                self.assertEqual(result.route, "RAG")
                self.assertEqual(result.answer, "An answer with evidence.")
                rag.assert_called_once_with("Explain this.", SYSTEM_PROMPT, top_k=4)
                self.assertEqual(generate.call_args.args[0], rag.return_value)

    def test_explicit_personal_evidence_takes_priority_over_model_routing(self):
        questions = (
            "Explain IVR and give the numerical findings from your research.",
            "Explain overfitting and describe how you addressed it in your own projects.",
            "Summarize Stefan’s published research findings.",
            "Write a LinkedIn draft about your accepted PyTorch contribution.",
            "What did you personally build at Tacoma Power?",
            "What roles are you looking for?",
        )
        for question in questions:
            with self.subTest(question=question):
                generate = Mock(return_value="DIRECT")
                self.assertEqual(route_message(question, generate), "RAG")
                generate.assert_not_called()

    def test_supplied_text_and_hypotheticals_keep_model_routing(self):
        questions = (
            "Rewrite this: Your research and projects were useful to the team.",
            "Suppose your research team rejects your proposal. What would you do?",
            "How do you design a benchmark for attention?",
        )
        for question in questions:
            with self.subTest(question=question):
                generate = Mock(return_value=" direct\n")
                self.assertEqual(route_message(question, generate), "DIRECT")
                generate.assert_called_once()

    def test_mixed_research_request_includes_evidence_in_answer_prompt(self):
        question = "Explain IVR and give the numerical findings from your research."
        with patch("backend.chat.build_rag_messages") as rag:
            rag.return_value = [{"role": "user", "content": "Recorded IVR results"}]
            generate = Mock(return_value="Here are the measured results.")
            result = answer_chat(ChatRequest(message=question), generate=generate)
        self.assertEqual(result.route, "RAG")
        rag.assert_called_once_with(question, SYSTEM_PROMPT, top_k=4)
        generate.assert_called_once()
        self.assertTrue(generate.call_args.kwargs["use_adapter"])
        self.assertEqual(generate.call_args.args[0], rag.return_value)

    def test_inference_and_retrieval_failures_propagate(self):
        generate = Mock(side_effect=RuntimeError("GPU failure"))
        with self.assertRaisesRegex(RuntimeError, "GPU failure"):
            answer_chat(ChatRequest(message="Hello"), generate=generate)
        generate = Mock(return_value="RAG")
        with patch("backend.chat.build_rag_messages", side_effect=FileNotFoundError("index")):
            with self.assertRaises(FileNotFoundError):
                answer_chat(ChatRequest(message="My projects?"), generate=generate)
        self.assertEqual(generate.call_count, 1)

    def test_empty_answer_is_an_error(self):
        with self.assertRaisesRegex(AssertionError, "empty answer"):
            answer_chat(ChatRequest(message="Hi"), generate=Mock(side_effect=["DIRECT", " "]))

    def test_invalid_rag_index_is_not_cached(self):
        with evaluation_directory() as root:
            (root / "chunks.json").write_text("[{}]", encoding="utf-8")
            embedder = Mock()
            modules = {
                "faiss": SimpleNamespace(read_index=Mock(return_value=SimpleNamespace(ntotal=2))),
                "sentence_transformers": SimpleNamespace(SentenceTransformer=embedder),
            }
            with patch.dict(sys.modules, modules), patch.object(rag, "RAG_INDEX_DIR", root):
                for _ in range(2):
                    with self.assertRaisesRegex(AssertionError, "vectors and chunks must match"):
                        rag.load_rag_once()
                self.assertIsNone(rag._embedder)
                embedder.assert_not_called()

    def test_existing_evaluation_artifacts_are_preserved(self):
        with evaluation_directory() as root:
            output = root / "results_v002.jsonl"
            output.write_text("existing evidence", encoding="utf-8")
            args = ["run_eval.py", "outputs/v002-qwen-stefan-lora", str(output), str(root / "scores_v002.csv")]
            with patch.object(sys, "argv", args), patch.object(run_eval, "answer_chat") as answer:
                with self.assertRaisesRegex(AssertionError, "already exist"):
                    run_eval.main()
                answer.assert_not_called()
            self.assertEqual(output.read_text(encoding="utf-8"), "existing evidence")

    def test_invalid_inputs_are_rejected_instead_of_coerced_or_clamped(self):
        invalid = [
            {"message": " "}, {"message": 123}, {"prompt": "hello"},
            {"message": "hi", "max_new_tokens": 0},
            {"message": "hi", "max_new_tokens": "50"},
            {"message": "hi", "max_new_tokens": 1001},
            {"message": "hi", "temperature": -1},
            {"message": "hi", "temperature": float("nan")},
            {"message": "hi", "top_p": 0},
            {"message": "hi", "top_p": float("inf")},
            {"message": "hi", "unexpected": True},
        ]
        for payload in invalid:
            with self.subTest(payload=payload), self.assertRaises(ValidationError):
                ChatRequest.model_validate(payload)

    def test_http_and_runpod_use_the_same_workflow(self):
        def respond(request):
            return answer_chat(request, generate=Mock(side_effect=["DIRECT", "Hello."]))

        with patch("backend.app.load_model") as loader, patch("backend.app.answer_chat", side_effect=respond):
            with TestClient(app) as client:
                response = client.post("/chat", json={"message": "Hi"})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(client.post("/chat", json={"message": " "}).status_code, 422)
                with patch("backend.handler.answer_chat", side_effect=respond):
                    self.assertEqual(response.json(), handler({"input": {"message": "Hi"}}))
            loader.assert_called_once_with(ADAPTER_DIR)
        self.assertEqual(response.json()["adapter_dir"], ADAPTER_DIR)
        with self.assertRaises(ValidationError):
            handler({"input": {"message": "Hi", "max_new_tokens": 5000}})

    def test_inference_restores_adapter_state_and_lock_after_failure(self):
        model = Mock(device="cuda")
        active = [True]

        @contextmanager
        def disabled():
            active[0] = False
            try:
                yield
            finally:
                active[0] = True

        def fail(**kwargs):
            self.assertFalse(active[0])
            self.assertFalse(kwargs["do_sample"])
            self.assertNotIn("temperature", kwargs)
            raise RuntimeError("generation failed")

        model.disable_adapter.side_effect = disabled
        model.generate.side_effect = fail
        tokenizer = Mock(pad_token_id=0)
        tokenizer.return_value.to.return_value = {"input_ids": SimpleNamespace(shape=(1, 2))}
        with patch.dict(sys.modules, {"torch": SimpleNamespace(inference_mode=nullcontext)}):
            with patch("backend.inference.load_model", return_value=(model, tokenizer)):
                with self.assertRaisesRegex(RuntimeError, "generation failed"):
                    generate_text([], max_new_tokens=8, temperature=0, top_p=1, use_adapter=False)
                self.assertTrue(active[0])
                model.generate.side_effect = None
                model.generate.return_value = [[1, 2, 3]]
                tokenizer.decode.return_value = " I can answer. "
                answer = generate_text([], max_new_tokens=10, temperature=0.7, top_p=0.9)
                self.assertEqual(answer, "I can answer.")
                self.assertEqual(model.generate.call_args.kwargs["temperature"], 0.7)
                tokenizer.decode.assert_called_once_with([3], skip_special_tokens=True)
        self.assertTrue(_generation_lock.acquire(blocking=False))
        _generation_lock.release()

    def test_evaluation_uses_shared_workflow_and_records_routes(self):
        with evaluation_directory() as root:
            adapter = root / "v002-adapter"
            adapter.mkdir()
            questions = root / "questions.jsonl"
            questions.write_text(json.dumps({
                "id": "check_1", "question": "Hello", "expected_route": "DIRECT",
            }) + "\n", encoding="utf-8")
            output, scores = root / "results_v002.jsonl", root / "scores_v002.csv"
            respond = partial(answer_chat, generate=Mock(side_effect=["DIRECT", "Hello."]))
            args = ["run_eval.py", str(adapter), str(output), str(scores), "--questions", str(questions)]
            with patch.object(sys, "argv", args), patch.object(run_eval, "answer_chat", side_effect=respond):
                run_eval.main()
            result = json.loads(output.read_text(encoding="utf-8"))
            summary = json.loads((root / "summary_v002.json").read_text(encoding="utf-8"))
            self.assertEqual(result["route"], "DIRECT")
            self.assertEqual(summary["routing"], {"counts": {"RAG": 0, "DIRECT": 1}, "labeled": 1, "correct": 1})
            self.assertIn("first person", summary["system_prompt"])
            self.assertIn("expected_route", scores.read_text(encoding="utf-8"))

    def test_routing_evaluation_has_unique_labeled_cases(self):
        rows = run_eval.load_jsonl(run_eval.ROOT / "evals/routing_questions.jsonl")
        self.assertEqual(len(rows), 40)
        self.assertEqual({row["expected_route"] for row in rows}, {"RAG", "DIRECT"})


if __name__ == "__main__":
    unittest.main()
