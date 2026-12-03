"""

running example:
python scripts/run_eval.py outputs/v001-qwen-stefan-lora evals/results_v001.jsonl evals/scores_v001.csv

run the scripts using the adapter from outputs/... and then stores the results in evals/results...
it also stores the metadata from the eval questions into evals/scores... 
and then I am supposed to fill it out manually with how close it is to my style.

"""

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from backend.chat import ChatRequest, ROUTER_PROMPT, answer_chat
from backend.config import SYSTEM_PROMPT
from backend.inference import REPETITION_PENALTY

MAX_NEW_TOKENS = 500
TEMPERATURE = 0.7
TOP_P = 0.9


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    assert rows, f"No evaluation questions in {path}"
    assert len({row['id'] for row in rows}) == len(rows), "Evaluation IDs must be unique."
    assert all("expected_route" not in row or row["expected_route"] in ("RAG", "DIRECT")
               for row in rows), "Expected routes must be RAG or DIRECT."
    return rows


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def metadata_cell(value):
    if value is None:
        return ""

    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)

    return str(value)


def write_score_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "id",
        "category",
        "eval_type",
        "difficulty",
        "question",
        "required_points",
        "failure_modes",
        "answer",
        "route",
        "expected_route",
        "sounds_like_me",
        "reasoning_style",
        "usefulness",
        "too_verbose",
        "too_generic",
        "hallucinated_personal_facts",
        "notes",
    ]

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            writer.writerow({
                "id": row.get("id", ""),
                "category": row.get("category", ""),
                "eval_type": row.get("eval_type", ""),
                "difficulty": row.get("difficulty", ""),
                "question": row.get("question", ""),
                "required_points": metadata_cell(row.get("required_points")),
                "failure_modes": metadata_cell(row.get("failure_modes")),
                "answer": row.get("answer", ""),
                "route": row["route"],
                "expected_route": row.get("expected_route", ""),
                "sounds_like_me": "",
                "reasoning_style": "",
                "usefulness": "",
                "too_verbose": "",
                "too_generic": "",
                "hallucinated_personal_facts": "",
                "notes": "",
            })


def infer_model_version(*paths: Path) -> str:
    for path in paths:
        match = re.search(r"v\d{3}", str(path))
        if match:
            return match.group(0)

    raise AssertionError("Adapter or evaluation filename must contain a vNNN version.")


def default_summary_file(score_file: Path) -> Path:
    stem = score_file.stem

    if stem.startswith("scores_"):
        return score_file.with_name(f"summary_{stem.removeprefix('scores_')}.json")

    return score_file.with_name(f"{stem}_summary.json")


def write_eval_summary(
    path: Path,
    model_version: str,
    adapter_dir: Path,
    eval_file: Path,
    output_file: Path,
    score_file: Path,
    results: list[dict],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    summary = {
        "model_version": model_version,
        "adapter_dir": str(adapter_dir.relative_to(ROOT)),
        "eval_questions": str(eval_file.relative_to(ROOT)),
        "eval_questions_sha256": sha256_file(eval_file),
        "eval_results": str(output_file.relative_to(ROOT)),
        "eval_results_sha256": sha256_file(output_file),
        "score_sheet": str(score_file.relative_to(ROOT)),
        "system_prompt": SYSTEM_PROMPT,
        "router_prompt": ROUTER_PROMPT,
        "routing": {
            "counts": {route: sum(row["route"] == route for row in results)
                       for route in ("RAG", "DIRECT")},
            "labeled": sum("expected_route" in row for row in results),
            "correct": sum(row["route"] == row.get("expected_route") for row in results),
        },
        "generation": {
            "max_new_tokens": MAX_NEW_TOKENS,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "repetition_penalty": REPETITION_PENALTY,
        },
        "reviewed_by": "",
        "decision": "pending_review",
        "summary": "",
        "notes": "",
    }

    path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description="Evaluate the shared routed chat workflow.")
    parser.add_argument("adapter_dir", type=Path)
    parser.add_argument("output_file", type=Path)
    parser.add_argument("score_file", type=Path)
    parser.add_argument("--questions", type=Path, default=Path("evals/eval_questions.jsonl"))
    args = parser.parse_args()
    adapter_dir = ROOT / args.adapter_dir
    output_file = ROOT / args.output_file
    score_file = ROOT / args.score_file
    summary_file = default_summary_file(score_file)
    eval_file = ROOT / args.questions
    assert len({path.resolve() for path in (output_file, score_file, summary_file)}) == 3, (
        "Evaluation output paths must be distinct."
    )
    assert not any(path.exists() for path in (output_file, score_file, summary_file)), (
        "Evaluation artifacts already exist; choose fresh output filenames."
    )

    if not adapter_dir.exists():
        raise FileNotFoundError(f"Missing adapter dir: {adapter_dir}")

    if not eval_file.exists():
        raise FileNotFoundError(f"Missing eval file: {eval_file}")

    eval_questions = load_jsonl(eval_file)
    model_version = infer_model_version(adapter_dir, output_file, score_file)

    results = []

    for item in eval_questions:
        question = item["question"]

        response = answer_chat(
            ChatRequest(
                message=question,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=TEMPERATURE,
                top_p=TOP_P,
            ),
            adapter_dir=str(adapter_dir),
        )
        result = dict(item)
        result.update(response.model_dump())
        result.update({
            "adapter_dir": str(adapter_dir.relative_to(ROOT)),
            "model_version": model_version,
        })

        results.append(result)

        idx = len(results)
        total = len(eval_questions)

        should_print = (
            idx == 1 or
            idx == total or
            idx % 5 == 0
        )

        if should_print:
            print("\n" + "=" * 80)
            print(f"Completed {idx}/{total}: {item.get('id')} - {item.get('category')}")
            print("\nQUESTION:")
            print(question)
            print("\nANSWER:")
            print(response.answer)
            print("ROUTE:", response.route)
            print("=" * 80)

    write_jsonl(output_file, results)
    write_score_csv(score_file, results)
    write_eval_summary(
        summary_file,
        model_version,
        adapter_dir,
        eval_file,
        output_file,
        score_file,
        results,
    )

    print(f"\nSaved eval results to: {output_file}")
    print(f"Saved score sheet to: {score_file}")
    print(f"Saved eval summary to: {summary_file}")


if __name__ == "__main__":
    main()
