"""Pair representation results only when their evaluation reference is identical."""
import argparse
from pathlib import Path
from tourism.data import read_json, write_json
from tourism.report import paired_test, holm

parser = argparse.ArgumentParser()
parser.add_argument("--llm", required=True, type=Path)
parser.add_argument("--lexical", required=True, type=Path)
parser.add_argument("--out", required=True)
args = parser.parse_args()
groups = {}
for path in sorted(args.lexical.glob("*_full.json")):
    left = read_json(args.llm / path.name)["rows"][-1]
    right = read_json(path)["rows"][-1]
    fields = ("user", "seed", "regime", "reference_hash", "action_hash", "context", "weights")
    if any(left[k] != right[k] for k in fields):
        raise ValueError(f"Unpaired episodes: {path.name}")
    groups.setdefault(left["regime"], []).append(left["net_utility"] - right["net_utility"])
counts = {r: len(v) for r,v in groups.items()}
manifest = read_json(args.lexical / "manifest.json")["signature"]
expected = {r: len(manifest["seeds"]) * manifest["users"] for r in manifest["regimes"]}
if counts != expected:
    raise ValueError(f"Expected all lexical cells {expected}, got {counts}")
write_json(args.out, {"metric":"LLM minus lexical net utility",
                     "paired_tests":holm([{"regime":r, **paired_test(v)} for r,v in sorted(groups.items())])})
