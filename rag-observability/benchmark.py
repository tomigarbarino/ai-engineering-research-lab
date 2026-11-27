"""Offline retrieval, extractive answers and source-level traces for a fictional guild."""
import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import re
from statistics import median
from time import perf_counter_ns
import tracemalloc

ROOT = Path(__file__).resolve().parent
STOP = set("a an the which who where what does do is at can i how to of in my for from after per are long".split())
K = 2
MIN_OVERLAP = 2
REPEATS = 7


def tokens(text):
    return [word for word in re.findall(r"[a-z0-9]+", text.lower()) if word not in STOP]


@dataclass(frozen=True)
class Section:
    id: str
    subject: str
    field: str
    text: str
    start: int
    end: int


def ingest(folder):
    docs, sections = {}, {}
    for path in sorted(folder.glob("*.md")):
        raw = path.read_text(encoding="utf-8").replace("\r\n", "\n")
        title = re.match(r"^# (\S+)[^\n]*\n", raw)
        if not title:
            raise ValueError(f"Missing subject in title of {path.name}")
        subject = title[1].lower()
        docs[path.stem] = raw
        headings = list(re.finditer(r"^## ([^\n]+)\n", raw, re.MULTILINE))
        if not headings:
            raise ValueError(f"Missing sections in {path.name}")
        for position, match in enumerate(headings):
            field = match[1].lower()
            key = f"{path.stem}#{field}"
            if key in sections:
                raise ValueError(f"Duplicate section {key}")
            boundary = headings[position + 1].start() if position + 1 < len(headings) else len(raw)
            body = raw[match.end():boundary]
            content = body.strip()
            if not content:
                raise ValueError(f"Empty section {key}")
            start = match.end() + len(body) - len(body.lstrip())
            sections[key] = Section(key, subject, field, content, start, start + len(content))
    if not sections:
        raise ValueError(f"No Markdown sections in {folder}")
    return docs, sections


class Index:
    def __init__(self, docs, sections, unit):
        self.members = {}
        if unit == "section":
            for key in sections:
                self.members[key] = [key]
        else:
            for name in docs:
                self.members[name] = [key for key in sections if key.split("#")[0] == name]
        self.counts = {}
        self.df = Counter()
        for key, ids in self.members.items():
            text = " ".join(sections[i].field + " " + sections[i].text for i in ids)
            counts = Counter(tokens(text))
            self.counts[key] = counts
            self.df.update(counts.keys())
        self.avg = sum(sum(x.values()) for x in self.counts.values()) / len(self.counts)

    def rank(self, question, method):
        terms = set(tokens(question))
        scores = []
        for key, counts in self.counts.items():
            common = sorted(terms.intersection(counts))
            score = float(len(common))
            if method == "bm25":
                score = 0.0
                length = sum(counts.values())
                for term in common:
                    df, tf = self.df[term], counts[term]
                    idf = math.log1p((len(self.counts) - df + 0.5) / (df + 0.5))
                    score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * length / self.avg))
            if score:
                scores.append((key, score))
        return sorted(scores, key=lambda x: (-x[1], x[0]))[:K]


def check_citation(answer, citation, docs, sections):
    if citation is None or citation["doc"] not in docs or not answer:
        return False
    section = sections.get(citation.get("section"))
    if section is None or section.id.split("#")[0] != citation["doc"]:
        return False
    doc = docs[citation["doc"]]
    start, end = citation["start"], citation["end"]
    return section.start <= start < end <= section.end and doc[start:end] == answer


def run_query(question, method, index, sections, docs):
    start = perf_counter_ns()
    ranked = index.rank(question, method)
    retrieved = [i for chunk, _ in ranked for i in index.members[chunk]]
    retrieve_end = perf_counter_ns()
    terms = set(tokens(question))
    candidates = []
    for key in retrieved:
        section = sections[key]
        match_count = len(terms.intersection(tokens(section.field + " " + section.text)))
        candidates.append((key, match_count))
    # Preserve retrieval order when the reader's lexical evidence is tied.
    candidates.sort(key=lambda x: -x[1])
    answer, citation, state = None, None, "insufficient_evidence"
    if candidates and candidates[0][1] >= MIN_OVERLAP:
        section = sections[candidates[0][0]]
        alternatives = {sections[i].text for i in retrieved
                        if (sections[i].subject, sections[i].field) == (section.subject, section.field)}
        if len(alternatives) > 1:
            state = "conflict"
        else:
            answer = section.text
            citation = {"doc": section.id.split("#")[0], "section": section.id,
                        "start": section.start, "end": section.end}
            state = "answer"
    read_end = perf_counter_ns()
    supported = check_citation(answer, citation, docs, sections) if answer else None
    finish = perf_counter_ns()
    return {"ranking": ranked, "evidence": retrieved, "reader_scores": candidates,
            "context_words": sum(len(sections[i].text.split()) for i in retrieved),
            "state": state, "answer": answer, "citation": citation, "quote_supported": supported,
            "spans_us": {"retrieve": (retrieve_end-start)/1000, "read": (read_end-retrieve_end)/1000,
                         "verify": (finish-read_end)/1000, "total": (finish-start)/1000}}


def assess(query, trace):
    if query["target"] == "answer":
        recall = len(set(query["acceptable_sources"]) & set(trace["evidence"])) / len(query["acceptable_sources"])
        correct = bool(trace["answer"] and query["expected_phrase"] in trace["answer"]
                       and trace["citation"]["section"] in query["acceptable_sources"])
        if correct:
            error = None
        elif not recall:
            error = "retrieval_miss"
        elif trace["state"] != "answer":
            error = "reader_abstained"
        else:
            error = "wrong_passage_selected"
    else:
        recall = None
        expected = "conflict" if query["target"] == "conflict" else "insufficient_evidence"
        correct = trace["state"] == expected
        error = None if correct else "incorrect_handling_of_" + query["target"]
    return {"evidence_recall": recall, "decision_correct": correct, "error": error}


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    docs, sections = ingest(ROOT / "corpus")
    questions = json.loads((ROOT / "questions.json").read_text(encoding="utf-8"))
    reports, traces = {}, []
    for unit in ("document", "section"):
        tracemalloc.start()
        index = Index(docs, sections, unit)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        for method in ("overlap", "bm25"):
            key = unit + "/" + method
            rows, elapsed = [], []
            for q in questions:
                times = []
                for _ in range(REPEATS):
                    trace = run_query(q["question"], method, index, sections, docs)
                    times.append(trace["spans_us"]["total"])
                elapsed.extend(times)
                trace.update(assess(q, trace))
                trace.update({"query_id": q["id"], "config": key, "trace_id": key + "/" + q["id"],
                              "repetition_total_us": times})
                rows.append(trace)
            traces.extend(rows)
            answered = [r for r in rows if r["answer"]]
            recalls = [r["evidence_recall"] for r in rows if r["evidence_recall"] is not None]
            reports[key] = {"queries": len(rows), "answerable": len(recalls),
                            "retrieval_recall_at_2": sum(recalls)/len(recalls),
                            "correct_decisions": sum(r["decision_correct"] for r in rows),
                            "answered": len(answered),
                            "correct_answers": sum(r["decision_correct"] for r in answered),
                            "supported_quotes": sum(r["quote_supported"] for r in answered),
                            "mutation_checks": {
                                "edited_quotes_detected": sum(
                                    not check_citation(r["answer"] + " Extra.", r["citation"], docs, sections)
                                    for r in answered),
                                "shifted_offsets_detected": sum(
                                    not check_citation(r["answer"], {**r["citation"], "start": r["citation"]["start"] + 1}, docs, sections)
                                    for r in answered),
                            },
                            "mean_context_words": sum(r["context_words"] for r in rows)/len(rows),
                            "median_us": median(elapsed), "p95_us": sorted(elapsed)[math.ceil(.95*len(elapsed))-1],
                            "index_peak_python_bytes": peak,
                            "errors": dict(Counter(r["error"] for r in rows if r["error"]))}
    report = {"python": platform.python_version(), "system": platform.system(),
              "documents": len(docs), "sections": len(sections), "repetitions": REPEATS,
              "document_sha256_lf": {k: sha256(v.encode()).hexdigest() for k,v in docs.items()},
              "measurements": reports}
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output / "traces.jsonl").write_text("".join(json.dumps(r) + "\n" for r in traces), encoding="utf-8")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 245" role="img"><title>Mean retrieved words per question</title><rect width="680" height="245" fill="#17212b"/><g fill="white" font-family="sans-serif" font-size="16"><text x="20" y="30">Mean retrieved words per question · 18 synthetic questions</text>']
    for i,(key,row) in enumerate(reports.items()):
        y = 65 + i * 44
        value = row["mean_context_words"]
        svg.append(f'<text x="20" y="{y}">{key}</text><rect x="200" y="{y-16}" width="{value*7:.1f}" height="19" fill="#95d4c3"/><text x="{210+value*7:.1f}" y="{y}">{value:.1f}</text>')
    (output / "figure.svg").write_text("\n".join(svg) + "</g></svg>\n", encoding="utf-8")
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    print(json.dumps(run(args.output), indent=2))
