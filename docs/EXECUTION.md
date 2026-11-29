# Experiment execution

Install with `python -m pip install -e '.[llm,plots]'`. Use one writer per output directory. Keep the source revision, frozen configuration, feature catalog and cache with the corresponding outputs.

```bash
bash scripts/pipeline.sh verify
```

The fixed extractor is Qwen2.5-0.5B-Instruct at revision `7ae557604adf67be50417f59c2c2f167def9a775`. The prompt requests a JSON object mapping tourism aspects to verbatim source quotations. An accepted quotation yields a binary presence feature of 1. Absent or rejected evidence remains masked. Report schema validity and the coverage of verified source substrings as technical diagnostics. An independent semantic annotation study would be needed to measure precision and recall. Set `PYTHON_BIN` to choose the interpreter for the shell stages.

```bash
bash scripts/pipeline.sh prepare
bash scripts/pipeline.sh tune
MAX_SECONDS=32400 bash scripts/pipeline.sh main
bash scripts/pipeline.sh report
bash scripts/pipeline.sh lexical
bash scripts/pipeline.sh backup
```

Hyperparameters for the recommender are selected on validation destinations. The confirmatory experiment uses test destinations and simulated responses. Report these results as a controlled simulation on tourism text cards. The reference simulator uses lexical features for both representation conditions.

The execution limit is checked between episodes. Restore the same `data/` and `results/` archives and rerun the same command to continue. Episode files are written atomically. Persist checkpoints in a durable directory or export archives periodically and before the runtime ends. Keep raw participant records and their backups private. A report produced during a time slice is provisional.

For the direct ranker use the same model revision as the extractor. Compare against the matching Bayesian random-query episode using the reporting script.

```bash
python -m tourism.cli direct --catalog data/catalog_llm.json --runs results/main --out results/direct --model Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775
python scripts/direct_report.py --direct results/direct --runs results/main --out results/direct_comparison.json
python -m tourism.cli benchmark --catalog data/catalog_llm.json --config results/hpo/selected.json --out results/latency.json
python scripts/judgment_budget.py --catalog data/catalog_llm.json --config results/hpo/selected.json
```

The candidate-code decoder is a separate diagnostic for format failure in the direct ranker. It selects the highest-scoring token among the supplied list codes, using the same candidate set and response history. Keep its results in a separate directory and retain all outcomes from free generation.

```bash
python -m tourism.cli direct --catalog data/catalog_llm.json --runs results/main --out results/direct_codes --model Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --decoder candidate-codes
python scripts/direct_report.py --direct results/direct_codes --runs results/main --out results/direct_codes_comparison.json
```

The survey and replay commands support a future stated-preference study. Any future collection should use the same semantic catalog snapshot for collection and replay.
