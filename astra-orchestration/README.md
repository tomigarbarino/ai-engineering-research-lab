# Reproducibility register

| Component | Fixture and runner | Cross-check | Execution / review |
|---|---|---|---|
| Evaluation | [Cases](../ai-evaluation/cases.csv), [runner](../ai-evaluation/run.py) | [Held-out decisions](../ai-evaluation/test-decisions.csv), [policy tests](../ai-evaluation/test_study.py) | Evaluation agent / retrieval agent |
| Retrieval | [Questions](../rag-observability/questions.json), [runner](../rag-observability/benchmark.py) | [Source-span checks, including mismatched section IDs](../rag-observability/test_benchmark.py) | Retrieval agent / architecture agent |
| Workflows | [Packets](../multi-agent-architectures/tasks.json), [runner](../multi-agent-architectures/experiment.py) | [Captured workflow order](../multi-agent-architectures/local.json), [scoring tests](../multi-agent-architectures/test_experiment.py) | Architecture agent / evaluation agent |
| Integration | [Shared verifier](../verify.py) | [SHA-256 inventory](../manifest.json) | Research agenda by Tomás Garbarino; implementation, coordination and cross-review by Codex agents |

[Portfolio record](https://tomasgarbarino.com/research/astra-orchestration)
