# Experiment execution

Install with `python -m pip install -e '.[llm,plots]'`. Use one writer per output directory. Keep the source revision, frozen configuration, feature catalog and cache with the corresponding outputs.

```bash
bash scripts/pipeline.sh verify
bash scripts/pipeline.sh pilot
```

The pilot writes a seeded sample of 40 validation cards, model outputs, and a blank annotation template in `data/model_pilot/`. Annotate all six aspects independently of the predictions using exact source spans and an empty list for absent aspects. Adjudicate the labels before model selection. The audit uses exact-match scoring against the accepted reference spans, so include acceptable alternative quotations. Set `PYTHON_BIN` to choose the interpreter for the shell stages.

```bash
python scripts/model_selection.py select --annotations data/model_pilot/adjudicated.json
bash scripts/pipeline.sh prepare
bash scripts/pipeline.sh tune
MAX_SECONDS=32400 bash scripts/pipeline.sh main
bash scripts/pipeline.sh report
bash scripts/pipeline.sh lexical
bash scripts/pipeline.sh backup
```

The freeze rule prefers 0.5B if JSON validity ≥ 95%, exact-evidence precision ≥ 85%, recall ≥ 65%, and F1 is within five absolute points of 3B. Otherwise select 3B if it meets the absolute gates. When neither passes, resolve extraction or annotation issues on validation before continuing. The model and immutable revision are consumed by the prepare stage.

The execution limit is checked between episodes. Restore the same `data/` and `results/` archives and rerun the same command to continue. Episode files are written atomically. Persist checkpoints in a durable directory or export archives periodically and before the runtime ends. Keep raw participant records and their backups private. A report produced during a time slice is provisional.

For the direct ranker, read the `model` and `revision` fields from `results/selected_model.json` and pass them to `--model` and `--revision`. Compare against the matching Bayesian random-query episode using the reporting script. If 0.5B is selected, repeat using 3B in a distinct output directory.

```bash
python -m tourism.cli direct --catalog data/catalog_llm.json --runs results/main --out results/direct --model MODEL --revision REVISION
python scripts/direct_report.py --direct results/direct --runs results/main --out results/direct_comparison.json
python -m tourism.cli benchmark --catalog data/catalog_llm.json --config results/hpo/selected.json --out results/latency.json
python scripts/judgment_budget.py --catalog data/catalog_llm.json --config results/hpo/selected.json
```

Human evaluation uses `tourism survey`, `tourism replay` and `tourism report`. Use the same semantic catalog snapshot for collection and replay. The random same-pair and different-pair controls replay both targets from the same logged pair pool, which supports retrospective comparison but cannot estimate presentation effects of actually asking different-pair questions.
