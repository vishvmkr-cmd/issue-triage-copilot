import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import URLError

from triage import DEFAULT_CASEBOOK, DEMO, Index, Source, load_sources, markdown, model_question, triage


class TriageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = Index(load_sources(DEFAULT_CASEBOOK))

    def test_paraphrased_reports_find_the_expected_first_issue(self):
        cases = {
            "Downloaded CSV has rows from an old date filter": "ISS-104",
            "Clicking Save twice made duplicate invoices for one customer": "ISS-117",
            "Escape closes the dialog but keyboard focus jumps to navigation": "ISS-128",
            "Mobile chart labels overlap in portrait orientation": "ISS-139",
        }
        for report, expected in cases.items():
            with self.subTest(report=report):
                self.assertEqual(triage(report, self.index)["evidence"][0]["id"], expected)

    def test_direct_and_linked_doc_appears_once_with_both_origins(self):
        note = triage(DEMO, self.index)
        docs = [r for r in note["evidence"] if r["id"] == "DOC-EXPORT"]
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0]["origins"], ["ISS-104", "document search"])
        self.assertIn("follow_references", [s["action"] for s in note["trace"]])

    def test_linked_doc_can_be_retrieved_without_overlapping_terms(self):
        records = {"I": Source("I", "issue", "Purple switch", "Toggle flickers.", ("D",)),
                   "D": Source("D", "doc", "Display guide", "Compare the latest refresh timestamps.")}
        note = triage("purple switch flickers", Index(records))
        self.assertEqual(note["evidence"][1]["origins"], ["I"])

    def test_documentation_only_case(self):
        source = Source("D", "doc", "Chart axis labels", "Compare weekly date labels.")
        note = triage("chart axis labels", Index({"D": source}))
        self.assertIn("expected behavior in D", note["next_step"])

    def test_unrelated_input_requests_clarification(self):
        note = triage("Astronomical nebula violet", self.index)
        self.assertEqual(note["status"], "needs_details")
        self.assertEqual(note["evidence"], [])
        self.assertEqual(note["trace"][-1]["action"], "request_details")

    def test_empty_report(self):
        with self.assertRaises(ValueError):
            triage("   ", self.index)

    def test_invalid_casebooks(self):
        row = {"id": "I", "kind": "issue", "title": "Example", "text": "Example evidence"}
        cases = [[], [row, row], [dict(row, links=["MISSING"])], [dict(row, kind="other")],
                 [dict(row, links="D")], [{}]]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.json"
            for records in cases:
                with self.subTest(records=records):
                    path.write_text(json.dumps(records), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_sources(path)

    def test_local_model_reply_is_attributed(self):
        note = triage(DEMO, self.index)
        result = {"question": "Which dates were visible in the CSV?", "sources": ["ISS-104"]}
        data = {"message": {"content": json.dumps(result)}}
        with patch("triage.urlopen", return_value=io.BytesIO(json.dumps(data).encode())) as mock:
            note["model_question"] = model_question(note, "local-test-model")
        request = mock.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/chat")
        self.assertFalse(json.loads(request.data)["stream"])
        self.assertIn(result["question"], markdown(note))

    def test_rejects_unknown_model_citations(self):
        data = {"message": {"content": json.dumps({"question": "Which date?", "sources": ["ISS-999"]})}}
        with patch("triage.urlopen", return_value=io.BytesIO(json.dumps(data).encode())):
            with self.assertRaisesRegex(ValueError, "unknown source"):
                model_question(triage(DEMO, self.index), "test-model")

    def test_model_failure_preserves_usable_note(self):
        from triage import main
        with patch("triage.urlopen", side_effect=URLError("offline")), \
                patch("sys.stdout", new_callable=io.StringIO) as out, \
                patch("sys.stderr", new_callable=io.StringIO) as err:
            main(["--demo", "--model", "test", "--format", "json"])
        self.assertEqual(json.loads(out.getvalue())["status"], "ready_for_review")
        self.assertIn("unavailable", err.getvalue())

    def test_cli_with_standard_input(self):
        run = subprocess.run([sys.executable, str(DEFAULT_CASEBOOK.with_name("triage.py")),
                              "--report", "-", "--format", "json"], input=DEMO, text=True,
                             capture_output=True, check=True)
        self.assertEqual(json.loads(run.stdout)["report"], DEMO)


if __name__ == "__main__":
    unittest.main()
