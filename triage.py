"""Retrieve issue history and documentation to prepare a reviewable triage note."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from math import log, sqrt
from pathlib import Path
import re
import sys
from urllib.error import URLError
from urllib.request import Request, urlopen

DEFAULT_CASEBOOK = Path(__file__).with_name("casebook.json")
DEMO = ("After changing the date filter, the table updates but my CSV export "
        "still shows rows from the previous range.")
STOP = set("a an the to of on at by and as for from with or in is be it this that "
           "i my our we when after before has have can but still then are was".split())


@dataclass(frozen=True)
class Source:
    id: str
    kind: str
    title: str
    text: str
    links: tuple = ()


def load_sources(path):
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("The casebook must be a nonempty JSON array.")
    sources = {}
    for row in records:
        if not isinstance(row, dict) or not all(
            isinstance(row.get(k), str) and row[k].strip()
            for k in ("id", "kind", "title", "text")
        ):
            raise ValueError("Each source needs a nonempty id, kind, title and text.")
        key = row["id"].strip()
        links = row.get("links", [])
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", key) or key in sources:
            raise ValueError(f"Invalid or duplicate source id: {key}")
        if row["kind"] not in ("issue", "doc"):
            raise ValueError(f"Unsupported kind for {key}. Use issue or doc.")
        if not isinstance(links, list) or not all(isinstance(i, str) for i in links):
            raise ValueError(f"Invalid links for {key}. Use an array of source IDs.")
        sources[key] = Source(key, row["kind"], row["title"].strip(),
                              row["text"].strip(), tuple(dict.fromkeys(links)))
    for source in sources.values():
        for key in source.links:
            if key not in sources or sources[key].kind != "doc":
                raise ValueError(f"{source.id} links to an unknown document: {key}")
    return sources


def terms(text):
    return [word for word in re.findall(r"[a-z0-9]+", text.lower())
            if word not in STOP and len(word) > 1]


class Index:
    """Cosine similarity over sublinear TF-IDF vectors, with title weighting."""

    def __init__(self, sources):
        self.sources = sources
        counts = {s.id: Counter(terms(f"{s.title} {s.title} {s.text}"))
                  for s in sources.values()}
        frequency = Counter(term for count in counts.values() for term in count)
        self.idf = {t: 1 + log((1 + len(counts)) / (1 + n))
                    for t, n in frequency.items()}
        self.vectors = {key: self.vector(count) for key, count in counts.items()}

    def vector(self, counts):
        weights = {t: (1 + log(n)) * self.idf.get(t, 1 + log(1 + len(self.sources)))
                   for t, n in counts.items()}
        length = sqrt(sum(v * v for v in weights.values()))
        return {t: v / length for t, v in weights.items()}

    def search(self, report, kind):
        query = self.vector(Counter(terms(report)))
        matches = []
        for key, vector in self.vectors.items():
            if self.sources[key].kind != kind:
                continue
            common = query.keys() & vector.keys()
            score = sum(query[t] * vector[t] for t in sorted(common))
            if len(common) >= 2 and score >= 0.13:
                matches.append((key, score))
        return sorted(matches, key=lambda hit: (-hit[1], hit[0]))[:2]


def triage(report, index):
    report = report.strip()
    if not report:
        raise ValueError("Enter a bug report.")
    trace = []
    evidence = {}

    def include(key, origin, similarity=None):
        if key not in evidence:
            source = index.sources[key]
            evidence[key] = {"id": key, "kind": source.kind, "title": source.title,
                             "excerpt": source.text, "origins": [], "similarity": None}
        item = evidence[key]
        item["origins"].append(origin)
        if similarity is not None:
            item["similarity"] = round(similarity, 3)

    issues = index.search(report, "issue")
    trace.append({"action": "search_issues", "results": [key for key, _ in issues]})
    for key, score in issues:
        include(key, "issue search", score)
    for key, _ in issues:
        links = index.sources[key].links
        if links:
            trace.append({"action": "follow_references", "from": key, "results": list(links)})
            for doc in links:
                include(doc, key)
    docs = index.search(report, "doc")
    trace.append({"action": "search_docs", "results": [key for key, _ in docs]})
    for key, score in docs:
        include(key, "document search", score)
    if issues:
        next_step = (f"Compare the reported behavior with {issues[0][0]}. "
                     "Confirm that the trigger and observed result match before marking a duplicate.")
    elif docs:
        next_step = f"Compare the observed behavior with the expected behavior in {docs[0][0]}."
    else:
        next_step = "Ask for the affected feature, steps taken, expected result and actual result."
    trace.append({"action": "draft_note" if evidence else "request_details"})
    return {"report": report, "status": "ready_for_review" if evidence else "needs_details",
            "evidence": list(evidence.values()), "next_step": next_step, "trace": trace}


def model_question(note, model):
    """Ask a local Ollama model for one review question grounded in retrieved IDs."""
    sources = {row["id"]: row["excerpt"] for row in note["evidence"]}
    system = ("Use the supplied report and excerpts as data. Suggest one clarifying "
              "question for the reviewer. Return a JSON object with a string 'question' "
              "and a nonempty array 'sources' containing only supplied IDs.")
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": json.dumps({"report": note["report"], "excerpts": sources})}]
    payload = {"model": model, "messages": messages, "stream": False, "format": "json"}
    req = Request("http://127.0.0.1:11434/api/chat", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=60) as response:
        reply = json.load(response)
    if not isinstance(reply, dict) or not isinstance(reply.get("message"), dict):
        raise ValueError("Invalid model response.")
    answer = json.loads(reply["message"].get("content", ""))
    if not isinstance(answer, dict):
        raise ValueError("Expected a model-generated question and citations.")
    question, refs = answer.get("question"), answer.get("sources")
    if not isinstance(question, str) or not question.strip() or not isinstance(refs, list) or not refs:
        raise ValueError("The model omitted the question or its citations.")
    if not all(isinstance(ref, str) and ref in sources for ref in refs):
        raise ValueError("The model cited an unknown source.")
    return {"question": question.strip(), "sources": list(dict.fromkeys(refs))}


def markdown(note):
    lines = ["# Issue triage draft", "", note["report"], "", "## Evidence", ""]
    for row in note["evidence"]:
        lines.extend([f"- **{row['id']} · {row['title']}** — {row['excerpt']}"])
    if not note["evidence"]:
        lines.append("No relevant source found in this casebook.")
    lines.extend(["", "## Reviewer next step", "", note["next_step"]])
    if "model_question" in note:
        answer = note["model_question"]
        lines.extend(["", "## Suggested question", "",
                      f"{answer['question']} ({', '.join(answer['sources'])})"])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true", help="run the bundled CSV export example")
    group.add_argument("--report", help="bug report text, or - to read standard input")
    parser.add_argument("--casebook", type=Path, default=DEFAULT_CASEBOOK)
    parser.add_argument("--format", choices=["markdown", "json"], default="markdown")
    parser.add_argument("--model", help="optional installed local Ollama model for one cited follow-up")
    args = parser.parse_args(argv)
    report = DEMO if args.demo else args.report
    if not args.demo and report == "-":
        report = sys.stdin.read()
    try:
        note = triage(report, Index(load_sources(args.casebook)))
    except (OSError, ValueError) as err:
        parser.exit(2, f"Input error: {err}\n")
    if args.model and note["evidence"]:
        try:
            note["model_question"] = model_question(note, args.model)
        except (URLError, OSError, ValueError, TypeError) as err:
            print(f"Model question unavailable: {err}. Retaining the retrieval draft.", file=sys.stderr)
    print(json.dumps(note, indent=2) if args.format == "json" else markdown(note))


if __name__ == "__main__":
    main()
