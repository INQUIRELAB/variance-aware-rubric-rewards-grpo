"""Writes items.json (500 rows) and items_extra.json (234 further prompts) for the generation and judge scripts.

The prompts and rubrics of HealthBench are not copied into this repository. This script downloads the public file of HealthBench and joins it by prompt_id.
As in the paper, the question is the first user message of the conversation.  usage: rebuild_prompts.py [healthbench_eval.jsonl]"""
import json, os, sys, urllib.request

URL = "https://openaipublic.blob.core.windows.net/simple-evals/healthbench/2025-05-07-06-14-12_oss_eval.jsonl"
path = sys.argv[1] if len(sys.argv) > 1 else "healthbench_eval.jsonl"
if not os.path.exists(path):
    urllib.request.urlretrieve(URL, path)
bench = {}
with open(path, encoding="utf-8") as h:
    for line in h:
        x = json.loads(line)
        bench[x["prompt_id"]] = x
here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "test_set")
for name, out in (("rows_500", "items.json"), ("rows_234", "items_extra.json")):
    items = []
    for line in open(os.path.join(here, name + ".jsonl"), encoding="utf-8"):
        r = json.loads(line)
        x = bench[r["prompt_id"]]
        assert [c["points"] for c in x["rubrics"]] == r["points"], r["prompt_id"]
        items.append({"sample_idx": r["sample_idx"], "prompt_id": r["prompt_id"], "prompt": next(m["content"] for m in x["prompt"] if m["role"] == "user"), "rubrics": x["rubrics"]})
    json.dump(items, open(out, "w"))
    print(out, len(items))
