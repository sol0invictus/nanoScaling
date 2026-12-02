"""Shared helpers for the critical-sequence-length study.

Everything paper-specific that is NOT in nanoScaling's core lives here, so the
core (models/, utils/) stays untouched:

  * SeqScaleConfig   - ExperimentConfig + the extra fields the study's YAMLs use
  * load_config      - YAML loader tolerant of unknown keys (old cluster configs /
                       checkpoint config dicts carry many fields we don't need)
  * doc_ids_from_tokens / make_doc_attn_mask - intra-document attention (Phase 4)
  * install_data_patches - document chopping (K-token pieces) and long-document
                       filtering, applied as in-process patches of utils.dataloader

Behaviour is identical to the code that produced the paper:
  - chopping applies to EVERY parquet loader (train and val), as in the original
    runs (chop_patch replaced the global tokenizer function);
  - long-doc filtering applies to the TRAIN split only.
"""

import dataclasses
import os
import sys
from dataclasses import dataclass

import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(HERE))  # .../nanoScaling
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.config import ExperimentConfig, ParametrizationConfig  # noqa: E402

EOT_TOKEN = 50256  # GPT-2 <|endoftext|>, used as BOS by the parquet dataloader


@dataclass
class SeqScaleConfig(ExperimentConfig):
    vocab_size: int = 50304  # GPT-2 vocab (50257) padded to a multiple of 64

    # Seed for model init / data order. Rank r uses seed + r (nanoGPT convention).
    seed: int = 1337

    # LR schedule: "cosine" (all main runs) or "wsd" (Appendix C probe).
    # For wsd, the first wsd_stable_frac of the post-warmup window sits at peak LR,
    # then decays linearly to min_lr.
    lr_schedule: str = "cosine"
    wsd_stable_frac: float = 0.8

    # Phase 4: tokens attend only to earlier tokens of their own document
    # (document boundary = EOT token). Applied to the train split; val losses
    # are computed without the mask, as in the original runs.
    use_doc_attn_mask: bool = False

    # Chopping intervention (Sec. 4.3): insert EOT every K tokens of every document.
    # 0 = off. (Original runs used env var GRAD_VAR_CHOP_MAX_DOC_LEN.)
    chop_max_doc_len: int = 0

    # Long-document filter (App. F): keep only train documents with >= N characters.
    # 0 = off. (Original runs used env var GRAD_VAR_MIN_DOC_CHARS; paper uses 12000.)
    min_doc_chars: int = 0


def _cast(v, like):
    t = type(like)
    if t in (int, float, bool, str) and not isinstance(v, t):
        try:
            if t is bool and isinstance(v, str):
                return v.lower() == "true"
            return t(v)
        except Exception:
            return v
    return v


def load_config(path_or_dict, strict: bool = False) -> SeqScaleConfig:
    """Load a SeqScaleConfig from a YAML path or a dict, ignoring unknown keys.

    `${VAR}` / `$VAR` in string values are expanded from the environment, so the
    generated configs can say  dataset: "${DATA_ROOT}/fineweb_edu".
    """
    if isinstance(path_or_dict, dict):
        data = dict(path_or_dict)
    else:
        with open(path_or_dict) as f:
            data = yaml.safe_load(f) or {}
    default = SeqScaleConfig()
    fields = {f.name for f in dataclasses.fields(SeqScaleConfig)}
    kwargs, unknown = {}, []
    for k, v in data.items():
        if k not in fields:
            unknown.append(k)
            continue
        if k == "parametrization":
            v = ParametrizationConfig(**v) if isinstance(v, dict) else v
        elif isinstance(v, str):
            v = os.path.expandvars(v)
            if "${" in v:
                raise ValueError(f"config key '{k}' = {v!r}: set the environment variable(s) "
                                 f"(export DATA_ROOT=... OUT_ROOT=...)")
        elif isinstance(v, list):
            v = [os.path.expandvars(x) if isinstance(x, str) else x for x in v]
        kwargs[k] = _cast(v, getattr(default, k)) if k != "parametrization" else v
    if unknown and strict:
        raise ValueError(f"unknown config keys: {unknown}")
    if unknown:
        print(f"[seqscale] ignoring unknown config keys: {sorted(unknown)}")
    return SeqScaleConfig(**kwargs)


def apply_cli_overrides(config, argv):
    """--key=value overrides (dot notation for nested, e.g. --parametrization.mode=MuP)."""
    for arg in argv:
        if "=" not in arg:
            continue
        assert arg.startswith("--"), f"bad override {arg}"
        key, val = arg[2:].split("=", 1)
        obj = config
        while "." in key:
            sub, key = key.split(".", 1)
            obj = getattr(obj, sub)
        cur = getattr(obj, key)
        setattr(obj, key, _cast(os.path.expandvars(val), cur) if not isinstance(cur, list) else val.split(","))
        print(f"Overriding: {key} = {getattr(obj, key)}")
    return config


# ---------------------------------------------------------------------------
# Intra-document attention mask
# ---------------------------------------------------------------------------

def doc_ids_from_tokens(x: torch.Tensor) -> torch.Tensor:
    """Per-token document index: bumps at every EOT (EOT starts a new doc).

    Identical to the original dataloader-side computation (cumsum over x == EOT).
    """
    return torch.cumsum((x == EOT_TOKEN).to(torch.int64), dim=1)


def make_doc_attn_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    """BoolTensor[B,1,T,T]: True where attention is allowed (causal AND same doc)."""
    B, T = doc_ids.shape
    same = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=doc_ids.device))
    return (same & causal.unsqueeze(0)).unsqueeze(1)


def doc_attn_mask_for(x: torch.Tensor) -> torch.Tensor:
    return make_doc_attn_mask(doc_ids_from_tokens(x))


# ---------------------------------------------------------------------------
# Data patches (chopping / long-doc filtering)
# ---------------------------------------------------------------------------

_CHOP_K = None
_MIN_CHARS = None


def install_chop(max_doc_len: int):
    """Chop every document into <= K-token pieces, each prefixed with EOT."""
    global _CHOP_K
    if not max_doc_len or max_doc_len <= 0:
        return
    if _CHOP_K is not None:
        assert _CHOP_K == max_doc_len, f"chop already installed with K={_CHOP_K}"
        return
    from utils import dataloader as _dl

    K = int(max_doc_len)

    def _chopped_tokenize(texts, enc):
        bos = enc.eot_token
        out = []
        for t in texts:
            body = enc.encode_ordinary(t)
            if not body:
                out.append([bos])
                continue
            for i in range(0, len(body), K):
                out.append([bos] + body[i:i + K])
        return out

    _dl._tokenize_texts = _chopped_tokenize
    _CHOP_K = K
    print(f"[seqscale] chopping ON: every document cut into <= {K}-token pieces (all splits)")


def install_longdoc(min_chars: int):
    """Drop train-split documents shorter than `min_chars` characters."""
    global _MIN_CHARS
    if not min_chars or min_chars <= 0:
        return
    if _MIN_CHARS is not None:
        assert _MIN_CHARS == min_chars
        return
    from utils import dataloader as _dl

    orig_create = _dl.create_parquet_dataloader
    orig_iter = _dl._iter_row_groups
    n = int(min_chars)

    def _filtered_iter(files, ddp_rank=0, ddp_world_size=1):
        for texts in orig_iter(files, ddp_rank, ddp_world_size):
            kept = [t for t in texts if len(t) >= n]
            if kept:
                yield kept

    def _patched_create(data_dir, split, *args, **kwargs):
        if split != "train":
            return orig_create(data_dir, split, *args, **kwargs)
        # create_parquet_dataloader builds its row-group iterator eagerly, so swapping
        # the iterator factory for the duration of the call filters this loader only.
        _dl._iter_row_groups = _filtered_iter
        try:
            return orig_create(data_dir, split, *args, **kwargs)
        finally:
            _dl._iter_row_groups = orig_iter

    _dl.create_parquet_dataloader = _patched_create
    _MIN_CHARS = n
    print(f"[seqscale] long-doc filter ON: train docs with < {n} chars dropped")


def install_data_patches(config):
    """Install chopping / long-doc filtering from config (env vars also honoured)."""
    k = config.chop_max_doc_len or int(os.environ.get("GRAD_VAR_CHOP_MAX_DOC_LEN", 0) or 0)
    m = config.min_doc_chars or int(os.environ.get("GRAD_VAR_MIN_DOC_CHARS", 0) or 0)
    install_chop(k)
    install_longdoc(m)
