# Issue Triage Copilot

A Python command-line copilot for developers reviewing bug reports. Give it a report and a local collection of past issues and documentation. It finds related cases, follows their documentation references, and drafts a triage note with source IDs and a suggested next step.

## Try the demo

Requires Python 3.9 or newer. The default workflow uses only the standard library.

```sh
git clone https://github.com/vishvmkr-cmd/issue-triage-copilot.git
cd issue-triage-copilot
python3 triage.py --demo
```

The demo describes a CSV download that retains an old date filter. The copilot returns **ISS-104**, a past report with the same symptom, and **DOC-EXPORT**, the contract governing which filter snapshot an export should use. A reviewer can compare the visible date range, request parameters, and exported rows before deciding whether to mark the new report as a duplicate.

## Triage a report

```sh
python3 triage.py --report "Clicking Save twice created two invoices for one customer"
python3 triage.py --demo --format json
python3 triage.py --report - --casebook my_cases.json < bug_report.txt
```

Markdown is the default output. JSON also includes each source's retrieval path, cosine similarity for direct matches, and an ordered trace of the actions taken.

## How the workflow decides what to do

1. Rank previous issues using cosine similarity on TF-IDF term vectors. Titles carry extra weight. A direct match requires two shared terms and a minimum score.
2. Follow documentation references from matching issues. This can find relevant documentation even when the reporter and the documentation use different words.
3. Search documentation directly and merge the results by source ID, retaining the reason for each match.
4. Draft a reviewer note using excerpts from the sources. If only documentation matches, suggest comparing the report against expected behavior. If no source matches, request the affected feature, steps, and expected and actual results.

The lexical retrieval works best when a report and casebook share some vocabulary. The similarity score ranks candidates. A human reviewer decides whether two reports describe the same bug.

## Optional local language model

With Ollama running on your computer and a model already installed, pass its name to add a follow-up question.

```sh
python3 triage.py --demo --model YOUR_INSTALLED_MODEL
```

The adapter sends the report and retrieved excerpts to the local chat endpoint. It asks for a question and supporting source IDs, then checks that every returned ID was retrieved. A reviewer still needs to assess the question. If the model is unavailable or returns invalid citations, the original triage draft is preserved. [Ollama chat API](https://docs.ollama.com/api/chat)

## Bring your own casebook

The included casebook has four fictional issue reports and four short documentation excerpts. Each record needs a unique ID, a kind, a title and its text. An issue can link to documentation IDs from the same file. For example:

```json
[
  {"id": "ISS-1", "kind": "issue", "title": "CSV uses an old filter",
   "text": "Exported rows reflected the previous date range.", "links": ["DOC-1"]},
  {"id": "DOC-1", "kind": "doc", "title": "Export contract",
   "text": "The CSV must use the date range shown in the table."}
]
```

## Run the tests

```sh
python3 -m unittest -v
```

The suite covers retrieval on paraphrased reports, source tracing and deduplication, weak matches, invalid records, CLI input, and the local-model adapter using simulated responses.
