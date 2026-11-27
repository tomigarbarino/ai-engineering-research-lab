# Retrieval and citation traces

Run `python benchmark.py` in this directory. Four retrieval configurations process 18 synthetic questions against seven fictional guild documents. The extractor returns a sentence or abstains. Each trace records retrieval, answer, source coordinates and error classification. Quote support checks source text and location. Relevance is scored separately against the fixture labels.

[Corpus](corpus) · [Questions and labels](questions.json) · [Benchmark](benchmark.py) · [72 traces](traces.jsonl) · [Metrics](results.json) · [Figure](figure.svg) · [Tests](test_benchmark.py) · [Portfolio record](https://tomasgarbarino.com/research/rag-observability)
