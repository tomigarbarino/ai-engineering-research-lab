# AI Engineering Research Lab

Three Python experiments with synthetic inputs, frozen results, figures and tests. Tomás Garbarino defined the research agenda. Codex agents implemented the experiments and checked the results. The local inference results are measurements of an eight-task fixture suite.

| Experiment | Technical files | Portfolio record |
|---|---|---|
| Selective evaluation and review queues | [ai-evaluation](ai-evaluation/README.md) | [Study record](https://tomasgarbarino.com/research/ai-evaluation) |
| Retrieval and citation tracing | [rag-observability](rag-observability/README.md) | [Study record](https://tomasgarbarino.com/research/rag-observability) |
| Agent workflow comparison | [multi-agent-architectures](multi-agent-architectures/README.md) | [Study record](https://tomasgarbarino.com/research/multi-agent-architectures) |

[Coordination and reproducibility register](astra-orchestration/README.md)

## Verify

From the repository root, run the following with Python 3.10 or later. The standard-library verifier checks the [file manifest](manifest.json), reruns the deterministic arms in a temporary directory, compares their stable outputs and runs the tests. Recorded local inference can be inspected offline.

```sh
python -B verify.py
```

For a separate local-model run, follow the [workflow instructions](multi-agent-architectures/README.md). Citation metadata is in [CITATION.cff](CITATION.cff).
