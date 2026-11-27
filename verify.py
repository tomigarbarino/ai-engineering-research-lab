"""Verify the frozen inventory and rerun the deterministic experiments offline."""
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STUDIES = ("ai-evaluation", "rag-observability", "multi-agent-architectures")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def equal(actual, expected, label):
    if actual != expected:
        raise ValueError(f"Frozen result mismatch: {label}")


def verify_inventory():
    entries = load(ROOT / "manifest.json")["files"]
    for relative, expected in entries.items():
        path = ROOT / relative
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        equal(actual, expected, relative)
    print(f"Verified {len(entries)} SHA-256 digests.", flush=True)


def run(study, *args):
    subprocess.run([sys.executable, "-B", *args], cwd=study, check=True,
                   stdout=subprocess.DEVNULL)


def without(record, keys):
    return {k: v for k, v in record.items() if k not in keys}


def compare_evaluation(source, replica):
    run(replica, "run.py")
    for name in ("cases.csv", "sensitivity.csv", "test-decisions.csv"):
        with (source / name).open(newline="", encoding="utf-8") as left, (replica / name).open(newline="", encoding="utf-8") as right:
            equal(list(csv.reader(right)), list(csv.reader(left)), name)
    equal(without(load(replica / "results.json"), {"python"}),
          without(load(source / "results.json"), {"python"}), "evaluation metrics")


def compare_retrieval(source, replica):
    run(replica, "benchmark.py")
    original = load(source / "results.json")
    repeat = load(replica / "results.json")
    omit = {"python", "system", "measurements"}
    equal(without(repeat, omit), without(original, omit), "corpus and protocol")
    omit = {"median_us", "p95_us", "index_peak_python_bytes"}
    for config in original["measurements"]:
        equal(without(repeat["measurements"][config], omit),
              without(original["measurements"][config], omit), config)
    def traces(folder):
        lines = (folder / "traces.jsonl").read_text(encoding="utf-8").splitlines()
        return [without(json.loads(line), {"spans_us", "repetition_total_us"}) for line in lines]
    equal(traces(replica), traces(source), "retrieval traces")


def compare_workflows(source, replica):
    run(replica, "experiment.py", "--backend", "controlled", "--out", "controlled.json")
    def summaries(folder):
        rows = load(folder / "controlled.json")["summary"]
        return [without(row, {"median_wall_ms"}) for row in rows]
    equal(summaries(replica), summaries(source), "controlled workflow counts")
    run(replica, "render.py")


def main():
    verify_inventory()
    comparisons = (compare_evaluation, compare_retrieval, compare_workflows)
    with tempfile.TemporaryDirectory() as temporary:
        for slug, compare in zip(STUDIES, comparisons):
            source = ROOT / slug
            replica = Path(temporary) / slug
            shutil.copytree(source, replica)
            compare(source, replica)
            equal((replica / "figure.svg").read_text(encoding="utf-8"),
                  (source / "figure.svg").read_text(encoding="utf-8"), slug + " figure")
            run(replica, "-m", "unittest", "discover")
            print(f"Reproduced {slug}.", flush=True)


if __name__ == "__main__":
    main()
