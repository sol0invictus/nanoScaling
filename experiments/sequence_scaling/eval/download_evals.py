"""Download the downstream benchmarks of Tables 7 and 17 as normalized JSONL.

    python eval/download_evals.py --out_dir $DATA_ROOT/eval_data

Writes <out_dir>/<task>/{test,validation}.jsonl with rows
    {"id": str, "question": str, "choices": [str, ...], "answer": int}

  mmlu           cais/mmlu "all", test         (14,042 questions)
  hellaswag      Rowan/hellaswag, validation   (10,042)
  arc_easy       allenai/ai2_arc ARC-Easy, test       (2,376)
  arc_challenge  allenai/ai2_arc ARC-Challenge, test  (1,172)
"""

import argparse
import json
import os


def _write(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows):>6d} rows -> {path}")


def mmlu(out):
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split="test")
    _write([{"id": f"mmlu-{i}", "subject": r.get("subject", ""), "question": r["question"],
             "choices": r["choices"], "answer": int(r["answer"])} for i, r in enumerate(ds)],
           os.path.join(out, "mmlu", "test.jsonl"))


def hellaswag(out):
    from datasets import load_dataset
    ds = load_dataset("Rowan/hellaswag", split="validation")
    rows = []
    for i, r in enumerate(ds):
        ctx = r["ctx_a"] + " " + r["ctx_b"].capitalize() if r.get("ctx_b") else r["ctx_a"]
        if r["label"] == "":
            continue
        rows.append({"id": r.get("ind", f"hellaswag-{i}"),
                     "question": (r.get("activity_label", "") + ": " + ctx).strip(": "),
                     "choices": r["endings"], "answer": int(r["label"])})
    _write(rows, os.path.join(out, "hellaswag", "validation.jsonl"))


def arc(out, task):
    from datasets import load_dataset
    ds = load_dataset("allenai/ai2_arc", "ARC-Easy" if task == "arc_easy" else "ARC-Challenge", split="test")
    l2i = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "1": 0, "2": 1, "3": 2, "4": 3, "5": 4}
    rows = []
    for i, r in enumerate(ds):
        labels, ak = r["choices"]["label"], r["answerKey"]
        if ak not in labels and ak not in l2i:
            continue
        rows.append({"id": r.get("id", f"{task}-{i}"), "question": r["question"],
                     "choices": list(r["choices"]["text"]),
                     "answer": labels.index(ak) if ak in labels else l2i[ak]})
    _write(rows, os.path.join(out, task, "test.jsonl"))


TASKS = {"mmlu": mmlu, "hellaswag": hellaswag,
         "arc_easy": lambda o: arc(o, "arc_easy"), "arc_challenge": lambda o: arc(o, "arc_challenge")}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tasks", default=",".join(TASKS))
    a = ap.parse_args()
    for t in a.tasks.split(","):
        TASKS[t.strip()](a.out_dir)
