# Workflow comparison

Eight synthetic telemetry packets run through four workflows. The [controlled arm](controlled.json) covers three fault conditions, including clean execution. The [local capture](local.json) contains 32 clean runs with Ollama and `qwen3.5:4b`. Counts describe these paired tasks. Timing depends on the host and scheduling. The deterministic backend implements the fixture rules directly.

Run from this directory. The second command requires a running local Ollama server with the named model already installed and writes a separate capture.

```sh
python experiment.py --backend controlled --out controlled-repeat.json
python experiment.py --backend local --out local-repeat.json
```

[Tasks](tasks.json) · [Runner](experiment.py) · [Figure](figure.svg) · [Figure generator](render.py) · [Tests](test_experiment.py) · [Portfolio record](https://tomasgarbarino.com/research/multi-agent-architectures)
