import argparse
import json
import re
from pathlib import Path


DEFAULT_CASE_FILE = Path(__file__).with_name("handbook_cases.jsonl")
ABSTENTION_MARKERS = (
    "don't know",
    "do not know",
    "not specified",
    "not stated",
    "not in the handbook",
    "not mentioned",
    "doesn't state",
    "does not state",
    "doesn't say",
    "does not say",
)


def load_cases(path):
    cases = []
    seen_ids = set()

    with path.open(encoding="utf-8") as case_file:
        for line_number, line in enumerate(case_file, start=1):
            if not line.strip():
                continue
            try:
                case = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {error}") from error

            required = {"id", "category", "question", "expected_evidence", "should_abstain"}
            missing = required - case.keys() if isinstance(case, dict) else required
            if missing:
                raise ValueError(
                    f"{path}:{line_number}: missing required fields: {', '.join(sorted(missing))}"
                )
            if not isinstance(case["id"], str) or not case["id"].strip():
                raise ValueError(f"{path}:{line_number}: id must be a non-empty string")
            if case["id"] in seen_ids:
                raise ValueError(f"{path}:{line_number}: duplicate case id {case['id']!r}")
            if not isinstance(case["category"], str) or not case["category"].strip():
                raise ValueError(f"{path}:{line_number}: category must be a non-empty string")
            if not isinstance(case["question"], str) or not case["question"].strip():
                raise ValueError(f"{path}:{line_number}: question must be a non-empty string")
            if not isinstance(case["expected_evidence"], list) or not all(
                isinstance(phrase, str) and phrase.strip()
                for phrase in case["expected_evidence"]
            ):
                raise ValueError(
                    f"{path}:{line_number}: expected_evidence must be a list of non-empty strings"
                )
            if not isinstance(case["should_abstain"], bool):
                raise ValueError(f"{path}:{line_number}: should_abstain must be a boolean")

            seen_ids.add(case["id"])
            cases.append(case)

    if not cases:
        raise ValueError(f"{path}: no evaluation cases found")
    return cases


def _normalize(text):
    return " ".join(text.casefold().split())


def _sentence_count(text):
    return len([part for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part])


def _is_abstention(answer):
    normalized = answer.casefold().replace("’", "'")
    return any(marker in normalized for marker in ABSTENTION_MARKERS)


def evaluate_case(case, chain_result):
    answer_message = chain_result["answer"]
    answer = answer_message.content
    if isinstance(answer, list):
        answer = "".join(
            part.get("text", "")
            for part in answer
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    else:
        answer = str(answer)
    answer = answer.strip()

    documents = chain_result["retrieved_docs"]
    retrieved_text = "\n".join(document.page_content for document in documents)
    expected_evidence = case["expected_evidence"]
    evidence_hit = (
        all(_normalize(phrase) in _normalize(retrieved_text) for phrase in expected_evidence)
        if expected_evidence
        else None
    )
    abstention_correct = _is_abstention(answer) == case["should_abstain"]
    within_sentence_limit = 0 < _sentence_count(answer) <= 3

    checks = {
        "answer_non_empty": bool(answer),
        "retrieved_expected_evidence": evidence_hit,
        "abstention_correct": abstention_correct,
        "within_three_sentences": within_sentence_limit,
    }
    automated_pass = all(value is not False for value in checks.values())
    automated_pass = automated_pass and all(
        checks[key] for key in ("answer_non_empty", "abstention_correct", "within_three_sentences")
    )

    return {
        "id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "reference_answer": case.get("reference_answer"),
        "answer": answer,
        "retrieved_documents": [
            {
                "source": document.metadata.get("source"),
                "page_index": document.metadata.get("page"),
                "text": document.page_content,
            }
            for document in documents
        ],
        "checks": checks,
        "answer_correct": "needs-human-review",
        "answer_grounded": "needs-human-review",
        "automated_pass": automated_pass,
    }


def run_evaluation(cases):
    from rag_app import build_rag_chain

    chain = build_rag_chain()
    results = [
        evaluate_case(case, chain.invoke({"question": case["question"]}))
        for case in cases
    ]
    category_summary = {}
    for result in results:
        category = category_summary.setdefault(
            result["category"], {"case_count": 0, "automated_pass_count": 0}
        )
        category["case_count"] += 1
        category["automated_pass_count"] += result["automated_pass"]

    evidence_results = [
        result["checks"]["retrieved_expected_evidence"]
        for result in results
        if result["checks"]["retrieved_expected_evidence"] is not None
    ]

    return {
        "summary": {
            "case_count": len(results),
            "automated_pass_count": sum(result["automated_pass"] for result in results),
            "evidence_case_count": len(evidence_results),
            "evidence_hit_count": sum(evidence_results),
            "by_category": category_summary,
            "human_review_required": True,
        },
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description="Run the handbook RAG golden-set evaluations.")
    parser.add_argument(
        "--cases",
        type=Path,
        default=DEFAULT_CASE_FILE,
        help=f"JSONL case file (default: {DEFAULT_CASE_FILE})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path for the full JSON report; otherwise print it to stdout.",
    )
    args = parser.parse_args()

    report = run_evaluation(load_cases(args.cases))
    output = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
        print(f"Evaluation report written to {args.output}")
    else:
        print(output)

    return 0 if report["summary"]["automated_pass_count"] == report["summary"]["case_count"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
