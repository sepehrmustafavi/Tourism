"""Prepare a validation-only extraction sample and freeze an audited model."""
import argparse
from collections import Counter
from pathlib import Path
from tourism.data import ASPECTS, Catalog, digest, read_json, write_json
from tourism.experiment import rng_for, split_catalog

MODELS = ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct")
THRESHOLDS = {"json_rate": .95, "precision": .85, "recall": .65, "max_f1_drop": .05}


def sample(catalog, directory, count):
    validation = split_catalog(Catalog(read_json(catalog)), "validation")
    ordered = sorted(validation.items, key=lambda item: item["id"])
    if not 1 <= count <= len(ordered):
        raise ValueError("Requested sample exceeds the validation catalog")
    rng_for("extraction-pilot", 7).shuffle(ordered)
    items = ordered[:count]
    write_json(directory / "sample.json", {**validation.payload, "items": items})
    write_json(directory / "protocol.json", {"ids": [i["id"] for i in items],
                                              "models": MODELS, "thresholds": THRESHOLDS})
    write_json(directory / "annotation_template.json", {
        i["id"]: {"text": i["text"], "aspects": {aspect: [] for aspect in ASPECTS}}
        for i in items
    })


def select(directory, annotation, output):
    protocol = read_json(directory / "protocol.json")
    if protocol["thresholds"] != THRESHOLDS or protocol["models"] != list(MODELS):
        raise ValueError("Unexpected selection protocol")
    sample_items = read_json(directory / "sample.json")["items"]
    gold = read_json(annotation)
    if set(gold) != set(protocol["ids"]):
        raise ValueError("Annotations must cover every sampled card")
    if not any(spans for card in gold.values() for spans in card["aspects"].values()):
        raise ValueError("Annotate source evidence before selecting a model")
    for item in sample_items:
        record = gold[item["id"]]
        if set(record["aspects"]) != set(ASPECTS) or record["text"] != item["text"]:
            raise ValueError("Annotations do not match the sample")
        for spans in record["aspects"].values():
            if not isinstance(spans, list) or any(not isinstance(s, str) or not s.strip() or s not in item["text"] for s in spans):
                raise ValueError("Use exact evidence spans or an empty list for absent aspects")
    metrics = []
    for name, model in zip(("small", "reference"), MODELS):
        path = directory / f"{name}.json"
        items = read_json(path)["items"]
        if [i["id"] for i in items] != protocol["ids"]:
            raise ValueError("Model outputs must come from the identical sample")
        counts = Counter()
        revisions = set()
        for item in items:
            if item["text"] != gold[item["id"]]["text"] or item["extraction"]["model"] != model:
                raise ValueError("Unexpected model or source text")
            revisions.add(item["extraction"]["revision"])
            counts["valid"] += item["extraction"]["status"] == "validated_spans"
            expected = gold[item["id"]]["aspects"]
            counts["present"] += sum(bool(spans) for spans in expected.values())
            for aspect, feature in item["features"].items():
                counts["predicted"] += 1
                span = feature["span"]
                counts["supported"] += any(span == marked for marked in expected[aspect])
        if len(revisions) != 1 or not next(iter(revisions)):
            raise ValueError("Expected a single immutable model revision")
        precision = counts["supported"] / max(1, counts["predicted"])
        recall = counts["supported"] / max(1, counts["present"])
        timing = read_json(str(path) + ".extraction_run.json")
        metrics.append({"model": model, "revision": revisions.pop(), "counts": dict(counts),
                        "json_rate": counts["valid"] / len(items), "precision": precision,
                        "recall": recall, "f1": 2*precision*recall/max(1e-12,precision+recall),
                        "timing": timing})
    small, reference = metrics
    def acceptable(m):
        return all(m[k] >= THRESHOLDS[k] for k in ("json_rate","precision","recall"))
    chosen = small if acceptable(small) and small["f1"] >= reference["f1"] - THRESHOLDS["max_f1_drop"] else reference
    write_json(directory / "selection_report.json", {"protocol": protocol, "annotation_sha": digest(gold), "models": metrics})
    if not acceptable(chosen):
        raise ValueError("Neither audited model met the selection rule")
    write_json(output, {k: chosen[k] for k in ("model","revision")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["sample","select"])
    cli.add_argument("--catalog", default="data/catalog_raw.json")
    cli.add_argument("--directory", type=Path, default=Path("data/model_pilot"))
    cli.add_argument("--count", type=int, default=40)
    cli.add_argument("--annotations")
    cli.add_argument("--out", default="results/selected_model.json")
    args = cli.parse_args()
    if args.stage == "sample":
        sample(args.catalog, args.directory, args.count)
    else:
        if not args.annotations:
            cli.error("--annotations is required")
        select(args.directory, args.annotations, args.out)
