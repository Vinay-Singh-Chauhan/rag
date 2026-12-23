import unittest
from types import SimpleNamespace

from run_evals import DEFAULT_CASE_FILE, evaluate_case, load_cases


def make_document(text):
    return SimpleNamespace(page_content=text, metadata={"page": 0, "source": "handbook.pdf"})


def make_result(answer, *documents):
    return {
        "answer": SimpleNamespace(content=answer),
        "retrieved_docs": list(documents),
    }


class EvalRunnerTests(unittest.TestCase):
    def test_loads_curated_cases_with_unique_ids(self):
        cases = load_cases(DEFAULT_CASE_FILE)

        self.assertGreaterEqual(len(cases), 5)
        self.assertEqual(len({case["id"] for case in cases}), len(cases))
        self.assertTrue(any(case["should_abstain"] for case in cases))

    def test_answerable_case_reports_retrieval_and_requires_human_quality_review(self):
        case = {
            "id": "work-hours",
            "category": "direct_lookup",
            "question": "What are the work hours?",
            "reference_answer": "9 AM to 5 PM.",
            "expected_evidence": ["9:00 AM to 5:00 PM"],
            "should_abstain": False,
        }

        result = evaluate_case(
            case,
            make_result(
                "The workday is 9:00 AM to 5:00 PM.",
                make_document("Monday through Friday, from 9:00 AM to 5:00 PM EST."),
            ),
        )

        self.assertTrue(result["automated_pass"])
        self.assertTrue(result["checks"]["retrieved_expected_evidence"])
        self.assertEqual(result["answer_correct"], "needs-human-review")
        self.assertEqual(result["answer_grounded"], "needs-human-review")

    def test_missing_evidence_and_long_answers_fail_automated_checks(self):
        case = {
            "id": "budget",
            "category": "direct_lookup",
            "question": "What is the learning budget?",
            "expected_evidence": ["$1,200"],
            "should_abstain": False,
        }

        result = evaluate_case(
            case,
            make_result(
                "The handbook says $900. It is annual. Ask HR for more. This is extra.",
                make_document("Annual learning budget: $900."),
            ),
        )

        self.assertFalse(result["automated_pass"])
        self.assertFalse(result["checks"]["retrieved_expected_evidence"])
        self.assertFalse(result["checks"]["within_three_sentences"])

    def test_unanswerable_case_passes_when_answer_abstains(self):
        case = {
            "id": "leave-duration",
            "category": "unanswerable",
            "question": "How many weeks of paid parental leave?",
            "expected_evidence": [],
            "should_abstain": True,
        }

        result = evaluate_case(
            case,
            make_result("The handbook does not state a parental leave duration."),
        )

        self.assertTrue(result["automated_pass"])
        self.assertTrue(result["checks"]["abstention_correct"])
        self.assertIsNone(result["checks"]["retrieved_expected_evidence"])


if __name__ == "__main__":
    unittest.main()
