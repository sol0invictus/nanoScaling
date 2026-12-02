"""Knowledge vs. reasoning probes for the looped-vs-dense study (proposal §8.3).

Every probe is log-prob scored: the model picks the candidate continuation with
the highest summed log-probability given the prompt, so accuracy stays graded
(chance = 1/n_candidates) even when 125M models cannot generate answers.

Reasoning (no world knowledge needed; Saunshi et al. "reasoning primitives"):
    var_hop/h{1..8}   multi-hop variable assignment  (a=3; b=a; c=b; c=?)
    p_hop/p{1..4}     p-hop induction over a random token sequence
    add/d{2,3,4}      d-digit addition
    brackets/n{1..6}  closing a stack of n open brackets
Knowledge (closed-book, memorised facts):
    knowledge/capital, knowledge/element, knowledge/currency, knowledge/language
    [+ lambada (last-word greedy match) when --lambada and `datasets` is available]

Programmatic:
    from probes import run_probes
    res = run_probes(model, device, n_loops=4, n_per=200)   # {'var_hop/h3': 0.41, ...}
CLI: see eval_depth_sweep.py --probes.
"""

import math
import random

import torch
import torch.nn.functional as F

REASONING = ('var_hop', 'p_hop', 'add', 'brackets')
KNOWLEDGE = ('knowledge',)

_WORDS = ("apple river stone cloud tiger window garden silver mirror candle forest "
          "bridge pencil ocean violin rocket button castle pepper ladder basket "
          "planet jacket anchor wheel feather harbor lantern marble meadow orange "
          "pillow saddle thunder velvet whistle yellow zipper copper dragon ember "
          "falcon glacier hammer island jungle kettle lemon mountain needle olive "
          "parrot quartz ribbon sunset temple umbrella valley walnut").split()

_CAPITALS = {
    'France': 'Paris', 'Germany': 'Berlin', 'Italy': 'Rome', 'Spain': 'Madrid',
    'Portugal': 'Lisbon', 'Japan': 'Tokyo', 'China': 'Beijing', 'India': 'Delhi',
    'Egypt': 'Cairo', 'Russia': 'Moscow', 'Canada': 'Ottawa', 'Australia': 'Canberra',
    'Brazil': 'Brasilia', 'Argentina': 'Buenos Aires', 'Greece': 'Athens',
    'Norway': 'Oslo', 'Sweden': 'Stockholm', 'Austria': 'Vienna', 'Poland': 'Warsaw',
    'Ireland': 'Dublin', 'Turkey': 'Ankara', 'Kenya': 'Nairobi', 'Peru': 'Lima',
    'Cuba': 'Havana', 'Thailand': 'Bangkok', 'Hungary': 'Budapest', 'Finland': 'Helsinki',
    'Denmark': 'Copenhagen', 'Chile': 'Santiago', 'Iran': 'Tehran',
}
_ELEMENTS = {
    'hydrogen': 'H', 'helium': 'He', 'lithium': 'Li', 'carbon': 'C', 'nitrogen': 'N',
    'oxygen': 'O', 'sodium': 'Na', 'magnesium': 'Mg', 'aluminium': 'Al', 'silicon': 'Si',
    'sulfur': 'S', 'chlorine': 'Cl', 'potassium': 'K', 'calcium': 'Ca', 'iron': 'Fe',
    'copper': 'Cu', 'zinc': 'Zn', 'silver': 'Ag', 'gold': 'Au', 'mercury': 'Hg',
    'lead': 'Pb', 'tin': 'Sn', 'neon': 'Ne', 'argon': 'Ar',
}
_CURRENCY = {
    'Japan': 'yen', 'Britain': 'pound', 'India': 'rupee', 'Mexico': 'peso',
    'Russia': 'ruble', 'Switzerland': 'franc', 'Poland': 'zloty', 'Sweden': 'krona',
    'China': 'yuan', 'Korea': 'won', 'Brazil': 'real', 'Israel': 'shekel',
    'Thailand': 'baht', 'Vietnam': 'dong',
}
_LANGUAGE = {
    'France': 'French', 'Germany': 'German', 'Italy': 'Italian', 'Spain': 'Spanish',
    'Portugal': 'Portuguese', 'Japan': 'Japanese', 'China': 'Chinese', 'Russia': 'Russian',
    'Greece': 'Greek', 'Poland': 'Polish', 'Sweden': 'Swedish', 'Turkey': 'Turkish',
    'Netherlands': 'Dutch', 'Hungary': 'Hungarian', 'Korea': 'Korean',
}


def _mc(prompt, answer, pool, rng, k=4, group=''):
    """Multiple choice: answer + (k-1) distractors drawn from pool."""
    d = [x for x in dict.fromkeys(pool) if x != answer]
    cands = [answer] + rng.sample(d, min(k - 1, len(d)))
    rng.shuffle(cands)
    return {'prompt': prompt, 'cands': [' ' + c for c in cands],
            'answer': cands.index(answer), 'group': group}


# ---------------------------------------------------------------------------
# Generators
# ---------------------------------------------------------------------------

def gen_var_hop(rng, hops):
    names = rng.sample('abcdefghijklmnopqrstuvwxyz', hops + 3)
    val = rng.randrange(10)
    chain = [f"{names[0]} = {val} ."]
    for i in range(1, hops):
        chain.append(f"{names[i]} = {names[i - 1]} .")
    # distractor assignments that do not touch the chain
    for j in range(hops, hops + 2):
        chain.append(f"{names[j]} = {rng.randrange(10)} .")
    # keep the chain in order but interleave distractors
    head, dist = chain[:hops], chain[hops:]
    for d in dist:
        head.insert(rng.randrange(len(head) + 1), d)
    prompt = ' '.join(head) + f" {names[hops - 1]} ="
    return _mc(prompt, str(val), [str(i) for i in range(10)], rng, k=4, group=f'h{hops}')


def gen_p_hop(rng, p, n=18):
    """Follow 'next word' pointers p times through a random word sequence."""
    seq = rng.sample(_WORDS, n)
    nxt = {seq[i]: seq[i + 1] for i in range(n - 1)}
    start = rng.choice(seq[:n - p])          # guarantees p hops stay inside seq
    cur = start
    for _ in range(p):
        cur = nxt[cur]
    prompt = ' '.join(seq) + f" . {p} hop{'s' if p > 1 else ''} from {start} ->"
    return _mc(prompt, cur, seq, rng, k=4, group=f'p{p}')


def gen_add(rng, digits):
    lo, hi = 10 ** (digits - 1), 10 ** digits - 1
    a, b = rng.randint(lo, hi), rng.randint(lo, hi)
    ans = a + b
    wrong = set()
    while len(wrong) < 3:
        w = ans + rng.choice([-10, -1, 1, 10, 100, -100, 2, -2])
        if w != ans and w > 0:
            wrong.add(w)
    cands = [ans] + sorted(wrong)
    rng.shuffle(cands)
    return {'prompt': f"{a} + {b} =", 'cands': [f" {c}" for c in cands],
            'answer': cands.index(ans), 'group': f'd{digits}'}


def gen_brackets(rng, n):
    closers = [')', ']', '}']
    opens = [rng.choice(range(3)) for _ in range(n)]
    prompt = 'open: ' + ' '.join('([{'[o] for o in opens) + ' close:'
    ans = ' '.join(closers[o] for o in reversed(opens))
    wrong = set()
    for _ in range(50):                      # bounded: tiny n has few distinct strings
        if len(wrong) == 3:
            break
        w = ' '.join(rng.choice(closers) for _ in range(n))
        if w != ans:
            wrong.add(w)
    cands = [ans] + sorted(wrong)
    rng.shuffle(cands)
    return {'prompt': prompt, 'cands': [' ' + c for c in cands],
            'answer': cands.index(ans), 'group': f'n{n}'}


def gen_knowledge(rng):
    kind = rng.choice(['capital', 'element', 'currency', 'language'])
    if kind == 'capital':
        k, a = rng.choice(list(_CAPITALS.items()))
        return _mc(f"The capital of {k} is", a, _CAPITALS.values(), rng, group='capital')
    if kind == 'element':
        k, a = rng.choice(list(_ELEMENTS.items()))
        return _mc(f"The chemical symbol for {k} is", a, _ELEMENTS.values(), rng, group='element')
    if kind == 'currency':
        k, a = rng.choice(list(_CURRENCY.items()))
        return _mc(f"The currency of {k} is the", a, _CURRENCY.values(), rng, group='currency')
    k, a = rng.choice(list(_LANGUAGE.items()))
    return _mc(f"The main language spoken in {k} is", a, _LANGUAGE.values(), rng, group='language')


def build_probes(n_per=200, seed=0):
    """Deterministic probe set: {family: [item, ...]} (same across arms/depths)."""
    rng = random.Random(seed)
    out = {'var_hop': [], 'p_hop': [], 'add': [], 'brackets': [], 'knowledge': []}
    for h in range(1, 9):
        out['var_hop'] += [gen_var_hop(rng, h) for _ in range(max(10, n_per // 8))]
    for p in range(1, 5):
        out['p_hop'] += [gen_p_hop(rng, p) for _ in range(max(10, n_per // 4))]
    for d in (2, 3, 4):
        out['add'] += [gen_add(rng, d) for _ in range(max(10, n_per // 3))]
    for n in range(1, 7):
        out['brackets'] += [gen_brackets(rng, n) for _ in range(max(10, n_per // 6))]
    out['knowledge'] = [gen_knowledge(rng) for _ in range(n_per)]
    return out


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

@torch.no_grad()
def _score_item(model, enc, item, device, n_loops, block_size, ctx):
    p_ids = enc.encode_ordinary(item['prompt'])
    seqs, spans = [], []
    for c in item['cands']:
        c_ids = enc.encode_ordinary(c)
        ids = (p_ids + c_ids)[-block_size:]
        seqs.append(ids)
        spans.append(len(c_ids))
    L = max(len(s) for s in seqs)
    x = torch.zeros(len(seqs), L, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s)           # right pad; padded positions ignored
    x = x.to(device)
    with ctx:
        logits = model.full_logits(x, n_loops=n_loops)
    lp = F.log_softmax(logits.float(), dim=-1)
    scores = []
    for i, (s, nc) in enumerate(zip(seqs, spans)):
        n = len(s)
        tgt = torch.tensor(s[n - nc:], device=device)
        pos = torch.arange(n - nc - 1, n - 1, device=device)
        scores.append(lp[i, pos, tgt].sum().item())
    return int(max(range(len(scores)), key=scores.__getitem__))


def run_probes(model, device, n_loops=None, n_per=200, seed=0, ctx=None,
               families=None):
    """Return {'<family>': acc, '<family>/<group>': acc, 'reasoning': acc,
    'knowledge_mean': acc}."""
    import tiktoken
    enc = tiktoken.get_encoding('gpt2')
    ctx = ctx or torch.autocast(device_type='cuda', dtype=torch.bfloat16) \
        if 'cuda' in str(device) else (ctx or torch.autocast('cpu', enabled=False))
    probes = build_probes(n_per, seed)
    model.eval()
    res, fam_acc = {}, {}
    for fam, items in probes.items():
        if families and fam not in families:
            continue
        by_group = {}
        for it in items:
            pred = _score_item(model, enc, it, device, n_loops,
                               model.config.block_size, ctx)
            by_group.setdefault(it['group'], []).append(pred == it['answer'])
        allc = [c for v in by_group.values() for c in v]
        res[fam] = sum(allc) / len(allc)
        fam_acc[fam] = res[fam]
        for g, v in sorted(by_group.items()):
            res[f'{fam}/{g}'] = sum(v) / len(v)
    reas = [fam_acc[f] for f in REASONING if f in fam_acc]
    if reas:
        res['reasoning_mean'] = sum(reas) / len(reas)
    if 'knowledge' in fam_acc:
        res['knowledge_mean'] = fam_acc['knowledge']
    return res


def chance_levels():
    """Chance accuracy per family (4-way MC; brackets n=1 has only 3 candidates)."""
    return {f: 0.25 for f in ('var_hop', 'p_hop', 'add', 'brackets', 'knowledge')}
