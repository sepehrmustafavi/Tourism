# Tourism preference disambiguation

An experimental framework for separating viewing and travel preferences in tourism content recommendation. It combines grounded semantic extraction, aspect-specific Bayesian transfer and decision-valued preference elicitation.

- [Evaluation protocol](docs/EVALUATION_PLAN.md)
- [Execution and reproducibility](docs/EXECUTION.md)

```bash
python -m pip install -e '.[llm,plots]'
bash scripts/pipeline.sh verify
```

The experiment keeps the elicitation policy, representation and final ranker comparisons distinct. Development fixtures are labeled separately from source-derived simulations and human stated preference records.
