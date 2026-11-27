# Selective evaluation

Run `python run.py` in this directory to regenerate the synthetic cases, fit a temperature on 600 calibration cases, select thresholds on 600 tuning cases and score 1,200 held-out cases. The random seeds, simulated costs and threshold grid are in [run.py](run.py). Review counts model a queue. Reviewer accuracy and time were not measured.

[All cases](cases.csv) · [Held-out decisions](test-decisions.csv) · [Threshold grid](sensitivity.csv) · [Metrics](results.json) · [Figure](figure.svg) · [Tests](test_study.py) · [Portfolio record](https://tomasgarbarino.com/research/ai-evaluation)
