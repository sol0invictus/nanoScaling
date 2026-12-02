"""Generate every training config of the paper + the measurement plan.

    python make_configs.py            # writes configs/<panel>/<run>.yaml and configs/plan.json

Paths are written as ${DATA_ROOT} / ${OUT_ROOT} and expanded from the environment
at load time, so the same configs work on any machine:

    export DATA_ROOT=/path/to/data      # fineweb_edu/, gutenberg/, val/{code_val,math_val,wikitext_val}
    export OUT_ROOT=/path/to/runs       # checkpoints land in $OUT_ROOT/<panel>/<run>/

Hyper-parameters are copied from the configs that produced the paper:
GPT + RMSNorm + RoPE + SwiGLU, tied embeddings, no bias, AdamW (beta1=0.9,
beta2=0.95, wd=0.1), grad clip 1.0, cosine 3e-4 -> 3e-5, bf16. Diagonal grid:
B*S = 524,288 tokens / step.

The micro-batch (`batch_size`) only sets memory use; the global batch is fixed by
batch_size * gradient_accumulation_steps (GAS is global and divided by the
number of GPUs). Change --micro_tokens to fit your GPUs; results do not depend on it.
"""

import argparse
import json
import os

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
TOK_PER_STEP = 524_288

MODELS = {
    "125m": dict(n_layer=12, n_head=12, n_embd=768),
    "350m": dict(n_layer=24, n_head=16, n_embd=1024),
    "1b":   dict(n_layer=24, n_head=16, n_embd=2048),
}
# default micro-batch tokens per GPU (fits 48-80 GB GPUs at bf16)
MICRO_TOKENS = {"125m": 16_384, "350m": 32_768, "1b": 16_384}

# per (scale, TPP): max_iters, warmup, eval_interval, checkpoint_interval (0 = every eval)
SCHED = {
    ("125m", 10): dict(max_iters=2384, warmup_iters=200, eval_interval=400, checkpoint_interval=0),
    ("125m", 40): dict(max_iters=9600, warmup_iters=200, eval_interval=1000, checkpoint_interval=1000),
    ("350m", 20): dict(max_iters=13360, warmup_iters=500, eval_interval=1000, checkpoint_interval=1000),
    ("350m", 40): dict(max_iters=26720, warmup_iters=500, eval_interval=1000, checkpoint_interval=2000),
    ("1b", 40):   dict(max_iters=76300, warmup_iters=500, eval_interval=500, checkpoint_interval=4000),
}

DIAG4 = [1024, 2048, 4096, 8192]


def diag(S):
    return (S, TOK_PER_STEP // S)


# ---------------------------------------------------------------------------
# Panels. Each run is (S_train, B_train); optional per-run overrides.
# measure: list of checkpoint steps to measure (the steps measured in the paper).
# ---------------------------------------------------------------------------
def every(step, last):
    return list(range(step, last + 1, step))


PANELS = {
    # ---- 125M @ 10 TPP: diagonal + column (fixed S) + row (fixed B), Table 9 ----
    "125m_10tpp": dict(scale="125m", tpp=10, corpus="fineweb_edu",
                       runs=[diag(S) for S in DIAG4]
                       + [(2048, 64), (2048, 128), (2048, 512)]      # column
                       + [(1024, 256), (4096, 256), (8192, 256)],    # row
                       measure="5_evals"),
    # ---- Chopping dose-response at 125M (Sec. 4.3, Fig. 5, Table 10) ----
    **{f"125m_10tpp_chop{K}": dict(scale="125m", tpp=10, corpus="fineweb_edu", chop=K,
                                   runs=[diag(S) for S in Ss], measure=[1200, 2000])
       for K, Ss in [(128, [2048, 4096]), (256, [1024, 2048, 4096]), (512, DIAG4),
                     (1024, DIAG4), (2048, [2048, 4096])]},
    # ---- Long-document filter at 125M (App. F, Fig. 12) ----
    "125m_10tpp_longdoc": dict(scale="125m", tpp=10, corpus="fineweb_edu", min_doc_chars=12000,
                               runs=[diag(S) for S in [2048, 4096, 8192]], measure=[1200, 2000]),
    # ---- 125M @ 40 TPP ----
    "125m_40tpp": dict(scale="125m", tpp=40, corpus="fineweb_edu",
                       runs=[diag(S) for S in DIAG4], measure=every(1000, 9000)),
    # ---- 350M @ 20 TPP (+ 1/B sweeps measured at step 11000, Fig. 2) ----
    "350m_20tpp": dict(scale="350m", tpp=20, corpus="fineweb_edu",
                       runs=[diag(S) for S in [1024, 2048, 4096]], measure=[4000, 7000, 11000]),
    # ---- Chopping at 350M, 3 seeds for orig and K=1024 (Fig. 11, Table 10) ----
    "350m_20tpp_seeds": dict(scale="350m", tpp=20, corpus="fineweb_edu",
                             runs=[(2048, 256, dict(seed=s)) for s in (1338, 1339)],
                             measure=[11000, 13000]),
    "350m_20tpp_chop1024": dict(scale="350m", tpp=20, corpus="fineweb_edu", chop=1024,
                                runs=[(2048, 256, dict(seed=s)) for s in (1337, 1338, 1339)],
                                measure=[11000, 13000]),
    "350m_20tpp_chop256": dict(scale="350m", tpp=20, corpus="fineweb_edu", chop=256,
                               runs=[diag(2048)], measure=[11000, 13000]),
    # ---- WSD schedule probe (App. C) ----
    "350m_20tpp_wsd": dict(scale="350m", tpp=20, corpus="fineweb_edu", lr_schedule="wsd",
                           runs=[diag(S) for S in DIAG4], ckpt=2000, measure=every(2000, 12000)),
    # ---- 350M @ 40 TPP, FineWeb and Gutenberg ----
    "350m_40tpp": dict(scale="350m", tpp=40, corpus="fineweb_edu",
                       runs=[diag(S) for S in DIAG4], measure=every(2000, 26000)),
    "350m_40tpp_gutenberg": dict(scale="350m", tpp=40, corpus="gutenberg",
                                 runs=[diag(S) for S in DIAG4], measure=every(4000, 24000) + [26000]),
    # ---- Intra-document attention masking (Sec. 6.3, Table 8, Tables 18-19) ----
    "350m_40tpp_docmask": dict(scale="350m", tpp=40, corpus="fineweb_edu", doc_mask=True,
                               runs=[diag(S) for S in DIAG4], measure=every(4000, 24000) + [26000]),
    # ---- 1B @ 40 TPP ----
    "1b_40tpp": dict(scale="1b", tpp=40, corpus="fineweb_edu",
                     runs=[diag(S) for S in DIAG4 + [16384]], measure=[4000 + 8000 * i for i in range(10)]),
    "1b_40tpp_gutenberg": dict(scale="1b", tpp=40, corpus="gutenberg",
                               runs=[diag(1024), diag(4096)], measure=[4000 + 8000 * i for i in range(10)]),
    "1b_40tpp_chop1024": dict(scale="1b", tpp=40, corpus="fineweb_edu", chop=1024,
                              runs=[diag(4096)], measure=[4000, 20000, 40000, 60000, 76000]),
    "1b_40tpp_chop256": dict(scale="1b", tpp=40, corpus="fineweb_edu", chop=256,
                             runs=[diag(4096)], measure=[4000, 20000, 40000, 60000, 76000]),
    "1b_40tpp_longdoc": dict(scale="1b", tpp=40, corpus="fineweb_edu", min_doc_chars=12000,
                             runs=[diag(4096)], measure=[76000]),
}

# Column/row runs at 125M keep 1.25B tokens, so their schedules are rescaled
# (values copied from the original configs).
ROWCOL_SCHED = {
    (2048, 64): dict(max_iters=9537, warmup_iters=670, eval_interval=1600),
    (2048, 128): dict(max_iters=4768, warmup_iters=330, eval_interval=800),
    (2048, 512): dict(max_iters=1192, warmup_iters=80, eval_interval=200),
    (1024, 256): dict(max_iters=4768, warmup_iters=330, eval_interval=800),
    (4096, 256): dict(max_iters=1192, warmup_iters=80, eval_interval=200),
    (8192, 256): dict(max_iters=596, warmup_iters=40, eval_interval=100),
}


def run_name(S, B, extra):
    name = f"s{S}_b{B}"
    if "seed" in extra and extra["seed"] != 1337:
        name += f"_seed{extra['seed']}"
    return name


def build(panel, spec, S, B, extra, micro_tokens):
    scale, tpp = spec["scale"], spec["tpp"]
    sched = dict(SCHED[(scale, tpp)])
    if panel == "125m_10tpp" and (S, B) in ROWCOL_SCHED:
        sched.update(ROWCOL_SCHED[(S, B)])
    if "ckpt" in spec:
        sched["checkpoint_interval"] = spec["ckpt"]
    micro_bs = max(1, min(B, micro_tokens // S))
    assert B % micro_bs == 0
    name = run_name(S, B, extra)
    cfg = {
        "out_dir": f"${{OUT_ROOT}}/{panel}/{name}",
        "dataset": f"${{DATA_ROOT}}/{spec['corpus']}",
        "val_datasets": [f"${{DATA_ROOT}}/val/{v}" for v in ("code_val", "math_val", "wikitext_val")],
        "init_from": "scratch",
        # global batch = batch_size * gradient_accumulation_steps (GAS divided by #GPUs)
        "batch_size": micro_bs,
        "gradient_accumulation_steps": B // micro_bs,
        "block_size": S,
        **MODELS[scale],
        "dropout": 0.0, "bias": False,
        "use_rmsnorm": True, "use_rope": True, "use_swiglu": True, "multiple_of": 256,
        "optimizer": "adamw", "learning_rate": 3e-4, "min_lr": 3e-5,
        "weight_decay": 0.1, "beta1": 0.9, "beta2": 0.95, "grad_clip": 1.0,
        "decay_lr": True, "lr_decay_iters": sched["max_iters"],
        "max_iters": sched["max_iters"], "warmup_iters": sched["warmup_iters"],
        "eval_interval": sched["eval_interval"], "eval_iters": 10, "log_interval": 10,
        "checkpoint_interval": sched["checkpoint_interval"],
        "keep_last_n_checkpoints": 0,          # keep all: trajectories are measured later
        "tensorboard_log": True,
        "device": "cuda", "dtype": "bfloat16", "compile": True, "backend": "nccl",
        "parametrization": {"mode": "SP"},
        "seed": extra.get("seed", 1337),
        "lr_schedule": spec.get("lr_schedule", "cosine"),
        "use_doc_attn_mask": bool(spec.get("doc_mask", False)),
        "chop_max_doc_len": int(spec.get("chop", 0)),
        "min_doc_chars": int(spec.get("min_doc_chars", 0)),
    }
    if cfg["lr_schedule"] == "wsd":
        cfg["wsd_stable_frac"] = 0.8
    ck = cfg["checkpoint_interval"] or cfg["eval_interval"]
    m = spec["measure"]
    steps = [cfg["eval_interval"] * i for i in range(1, 6)] if m == "5_evals" else list(m)
    for s in steps:
        assert s % ck == 0 and s <= cfg["max_iters"], (panel, name, s, ck)
    return name, cfg, steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "configs"))
    ap.add_argument("--micro_tokens", type=int, default=0,
                    help="tokens per GPU micro-batch (default: per-scale value)")
    args = ap.parse_args()

    plan = []
    for panel, spec in PANELS.items():
        os.makedirs(os.path.join(args.out, panel), exist_ok=True)
        for r in spec["runs"]:
            S, B = r[0], r[1]
            extra = r[2] if len(r) > 2 else {}
            mt = args.micro_tokens or MICRO_TOKENS[spec["scale"]]
            name, cfg, steps = build(panel, spec, S, B, extra, mt)
            path = os.path.join(args.out, panel, f"{name}.yaml")
            with open(path, "w") as f:
                f.write(f"# {panel}/{name}: generated by make_configs.py - do not edit by hand\n")
                yaml.safe_dump(cfg, f, sort_keys=False)
            plan.append({"panel": panel, "run": name, "config": os.path.relpath(path, HERE),
                         "scale": spec["scale"], "S_train": S, "B_train": B,
                         "measure_steps": steps})
    with open(os.path.join(args.out, "plan.json"), "w") as f:
        json.dump(plan, f, indent=1)
    n_meas = sum(len(p["measure_steps"]) for p in plan)
    print(f"wrote {len(plan)} configs in {len(PANELS)} panels, {n_meas} checkpoint measurements -> {args.out}")


if __name__ == "__main__":
    main()
