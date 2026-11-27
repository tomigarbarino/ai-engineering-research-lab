"""Offline comparison of orchestration patterns with one optional local inference arm."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import platform
from pathlib import Path
import statistics
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
API = "http://127.0.0.1:11434/api/"
MODEL = "qwen3.5:4b"
FIELDS = ("thermal", "pressure")
MODES = ("single", "sequential", "parallel", "routed")
LABELS = ("pass", "hold", "review", "skip")
RULE = ("Classify each requested telemetry channel. Null channel: skip. Empty reads: review. "
        "All reads inside the inclusive min/max range: pass. All outside: hold. Mixed: review. "
        "Return a JSON object with exactly the requested channel keys and lowercase labels. ")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def api(path, data=None):
    payload = json.dumps(data).encode() if data is not None else None
    request = Request(API + path, data=payload, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=180) as response:
        return json.load(response)


def oracle(channel):
    if channel is None:
        return "skip"
    inside = [channel["min"] <= value <= channel["max"] for value in channel["reads"]]
    if not inside or any(inside) != all(inside):
        return "review"
    return "pass" if all(inside) else "hold"


def execute(task, mode, backend, fault="clean"):
    started = time.perf_counter()
    events = []
    out = {}
    faulty = set()

    def call(fields, previous=None):
        start = time.perf_counter()
        evidence = {key: task[key] for key in fields}
        prompt = RULE + "Requested channels: " + json.dumps(evidence, sort_keys=True)
        if previous:
            prompt += ". Prior stage output for context: " + json.dumps(previous)
        limit = 96 if mode == "single" else 48
        event = {"fields": list(fields), "prompt": prompt, "output_budget": limit,
                 "prompt_tokens": 0, "output_tokens": 0}
        try:
            if "pressure" in fields and fault in ("transient", "persistent"):
                # An injected failure is a transport error before inference.
                if fault == "persistent" or "pressure" not in faulty:
                    faulty.add("pressure")
                    raise ConnectionError("injected transport failure")
            if backend == "local":
                reply = api("generate", {"model": MODEL, "prompt": prompt, "stream": False,
                                        "think": False, "format": "json", "keep_alive": "5m",
                                        "options": {"temperature": 0, "seed": 42, "num_ctx": 2048,
                                                    "num_predict": limit}})
                event.update(prompt_tokens=reply["prompt_eval_count"], output_tokens=reply["eval_count"],
                             raw=reply["response"])
                value = json.loads(reply["response"])
                if not isinstance(value, dict) or set(value) != set(fields) or any(v not in LABELS for v in value.values()):
                    raise ValueError("invalid result schema")
            else:
                value = {key: oracle(task[key]) for key in fields}
            event["status"] = "ok"
            return value
        except (ValueError, KeyError, OSError) as error:
            event.update(status="error", reason=str(error))
            return {}
        finally:
            event["elapsed_ms"] = round((time.perf_counter() - start) * 1000, 4)
            events.append(event)

    def run_stage(fields, previous=None):
        result = call(fields, previous)
        # Retry once only for the controlled transient/persistent transport injection.
        if not result and backend == "controlled" and fault != "clean":
            result = call(fields, previous)
        return result

    if mode == "single":
        out = run_stage(FIELDS)
    elif mode == "sequential":
        out = run_stage(("thermal",))
        # Fail closed if the first stage never returned a valid structure.
        if out:
            out.update(run_stage(("pressure",), out.copy()))
    else:
        active = [key for key in FIELDS if mode == "parallel" or task[key] is not None]
        out = {key: "skip" for key in FIELDS if key not in active}
        with ThreadPoolExecutor(max_workers=2) as pool:
            for partial in pool.map(lambda key: run_stage((key,)), active):
                out.update(partial)
    return {"task": task["id"], "mode": mode, "fault": fault, "output": out,
            "wall_ms": round((time.perf_counter() - started) * 1000, 3), "events": events,
            "completed": set(out) == set(FIELDS), "exact": out == task["gold"],
            "correct_fields": sum(out.get(key) == task["gold"][key] for key in FIELDS),
            "manual_queue": any(out.get(key, "review") == "review" for key in FIELDS)}


def summarize(rows):
    summary = []
    for fault in sorted({r["fault"] for r in rows}):
        for mode in MODES:
            group = [r for r in rows if r["mode"] == mode and r["fault"] == fault]
            events = [e for r in group for e in r["events"]]
            summary.append({"fault": fault, "mode": mode, "n": len(group),
                            "complete": sum(r["completed"] for r in group),
                            "exact": sum(r["exact"] for r in group),
                            "correct_fields": sum(r["correct_fields"] for r in group),
                            "manual_queue": sum(r["manual_queue"] for r in group),
                            "calls": len(events), "errors": sum(e["status"] == "error" for e in events),
                            "input_tokens": sum(e["prompt_tokens"] for e in events),
                            "output_tokens": sum(e["output_tokens"] for e in events),
                            "median_wall_ms": round(statistics.median(r["wall_ms"] for r in group), 3)})
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["controlled", "local"], default="controlled")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tasks = read_json(ROOT / "tasks.json")
    env = {"python": platform.python_version(), "os": platform.system(), "machine": platform.machine()}
    if args.backend == "local":
        env.update(ollama_version=api("version")["version"],
                   model=next(m for m in api("tags")["models"] if m["name"] == MODEL))
        # Exclude initial loading from the measured runs.
        api("generate", {"model": MODEL, "prompt": "Return OK.", "stream": False, "think": False,
                         "options": {"num_ctx": 2048, "num_predict": 4}})
    rows = []
    faults = ["clean"] if args.backend == "local" else ["clean", "transient", "persistent"]
    for fault in faults:
        for i, task in enumerate(tasks):
            rotation = i % len(MODES)
            for mode in MODES[rotation:] + MODES[:rotation]:
                rows.append(execute(task, mode, args.backend, fault))
    args.out.write_text(json.dumps({"backend": args.backend, "environment": env,
                                    "summary": summarize(rows), "runs": rows}, indent=2) + "\n",
                        encoding="utf-8")


if __name__ == "__main__":
    main()
