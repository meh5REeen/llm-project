"""Stage 1 Task 10: grouped train/val/test split of SFT v2 with leakage checks (reads v2, never modifies v1/v2 inputs).
Grouping (union-find) joins records that share: source record id, article hash, URL, normalized prompt, normalized pair,
translation counterparts (response of one == a prompt line of another), and near-duplicate prompts (MinHash, est. Jaccard >= 0.8).
Whole groups go to one split, so originals/variants/near-duplicates never straddle splits."""
import argparse, collections, hashlib, json, random, re, sys, unicodedata
from pathlib import Path
import numpy as np

SEED = 42
IN = Path('data/sft/selected/selected.jsonl'); OUT = Path('data/sft/final')
RATIOS = (0.90, 0.05, 0.05); NAMES = ('train', 'val', 'test')
PUNCT = re.compile(r'[^\w\s]', re.U)


def norm(t): return ' '.join(PUNCT.sub(' ', unicodedata.normalize('NFKC', t).lower()).split())
def H(t): return hashlib.sha1(t.encode('utf-8')).hexdigest()[:20]


class DSU:
    def __init__(s, n): s.p = list(range(n))
    def f(s, x):
        while s.p[x] != x: s.p[x] = s.p[s.p[x]]; x = s.p[x]
        return x
    def u(s, a, b): s.p[s.f(a)] = s.f(b)


def _mix(v):
    """splitmix64-style finalizer (uint64 wraparound intended): decorrelates permutations, unlike a linear (a*x+b) hash."""
    with np.errstate(over='ignore'):
        v = (v ^ (v >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        v = (v ^ (v >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return v ^ (v >> np.uint64(31))


def minhash_sigs(texts, k=5, perms=64):
    seeds = np.random.RandomState(SEED).randint(0, 2**62, perms, dtype=np.int64).astype(np.uint64); sigs = []
    with np.errstate(over='ignore'):
        for t in texts:
            w = t.split(); sh = {int(H(' '.join(w[i:i + k])), 16) % (2**62) for i in range(max(1, len(w) - k + 1))}
            x = np.array(sorted(sh), dtype=np.uint64)[:, None]
            sigs.append(_mix(x ^ seeds).min(axis=0))
    return np.array(sigs)


def main():
    rows = [json.loads(l) for l in IN.open(encoding='utf-8')]
    n = len(rows); d = DSU(n)
    prompt = [r['messages'][0]['content'] for r in rows]; resp = [r['messages'][1]['content'] for r in rows]
    np_, nr = [norm(t) for t in prompt], [norm(t) for t in resp]
    link = collections.defaultdict(list)
    for i, r in enumerate(rows):
        for kind, v in (('src', f"{r['source']}|{r['source_id']}"), ('art', r.get('article_hash')), ('url', r.get('url')), ('prompt', H(np_[i])), ('pair', H(np_[i] + '||' + nr[i]))):
            if v: link[(kind, v)].append(i)
    prompt_line = collections.defaultdict(list)       # translation counterparts: response of A equals a prompt line of B
    for i, r in enumerate(rows):
        if r['category'] == 'translation':
            for ln in prompt[i].split('\n'):
                s = norm(ln)
                if len(s) >= 15: prompt_line[H(s)].append(i)
    for i, r in enumerate(rows):
        if r['category'] == 'translation' and len(nr[i]) >= 15:
            for j in prompt_line.get(H(nr[i]), []): link[('trans', H(nr[i]))] += [i, j]
    stats = {'link_kinds': collections.Counter()}
    for (kind, _), ids in link.items():
        if len(set(ids)) > 1:
            stats['link_kinds'][kind] += 1
            for x in ids[1:]: d.u(ids[0], x)
    sig = minhash_sigs(np_); bands = collections.defaultdict(list)
    for i in range(n):
        for b in range(16): bands[(b, tuple(sig[i, b * 4:(b + 1) * 4]))].append(i)
    near = 0
    for ids in bands.values():
        if 1 < len(ids) <= 50:
            for x in ids[1:]:
                if (sig[ids[0]] == sig[x]).mean() >= 0.8 and d.f(ids[0]) != d.f(x): d.u(ids[0], x); near += 1
    stats['near_duplicate_merges'] = near
    groups = collections.defaultdict(list)
    for i in range(n): groups[d.f(i)].append(i)
    strata = collections.defaultdict(list)
    for g, ids in groups.items(): strata[collections.Counter(f"{rows[i]['category']}|{rows[i]['candidate_language']}" for i in ids).most_common(1)[0][0]].append(ids)
    split_of = {}
    rng = random.Random(SEED)
    for s in sorted(strata):
        gl = sorted(strata[s], key=lambda ids: rows[ids[0]]['uid']); rng.shuffle(gl)
        total = sum(len(g) for g in gl); tgt = [round(total * RATIOS[1]), round(total * RATIOS[2])]; cnt = [0, 0]
        for g in gl:
            k = 'test' if cnt[1] < tgt[1] else 'val' if cnt[0] < tgt[0] else 'train'
            if k == 'test': cnt[1] += len(g)
            elif k == 'val': cnt[0] += len(g)
            for i in g: split_of[i] = k
    OUT.mkdir(parents=True, exist_ok=True)
    for nm in NAMES:
        with (OUT / f'{nm}.jsonl').open('w', encoding='utf-8', newline='\n') as f:
            for i in range(n):
                if split_of[i] == nm: f.write(json.dumps({**rows[i], 'sft_split': nm, 'group_id': H(str(d.f(i)))}, ensure_ascii=False) + '\n')
    # verification: no key shared across splits
    viol = {}
    for kind in ('src', 'art', 'url', 'prompt', 'pair', 'trans'):
        v = 0
        for (k, _), ids in link.items():
            if k == kind and len({split_of[i] for i in ids}) > 1: v += 1
        viol[kind] = v
    cross_near = sum(1 for ids in bands.values() for x in ids[1:] if (sig[ids[0]] == sig[x]).mean() >= 0.8 and split_of[ids[0]] != split_of[x])
    rep = {'seed': SEED, 'input': str(IN), 'records': n, 'groups': len(groups), 'largest_group': max(len(g) for g in groups.values()),
           'split_counts': dict(collections.Counter(split_of.values())),
           'by_split_language': {nm: dict(collections.Counter(rows[i]['candidate_language'] for i in range(n) if split_of[i] == nm)) for nm in NAMES},
           'by_split_category': {nm: dict(collections.Counter(rows[i]['category'] for i in range(n) if split_of[i] == nm)) for nm in NAMES},
           'link_kinds_merged': dict(stats['link_kinds']), 'near_duplicate_merges': near,
           'cross_split_violations': viol, 'cross_split_near_duplicate_pairs_minhash_0.8': cross_near,
           'checks_performed': ['source record id', 'article hash', 'URL', 'normalized exact prompt', 'normalized prompt+response pair', 'translation counterparts (response == prompt line)', 'MinHash near-duplicate prompts (5-word shingles, 64 perms, 16 bands, est. Jaccard>=0.8)'],
           'limitations': ['MinHash with banding can miss near-duplicates below ~0.8 similarity', 'no semantic/paraphrase leakage detection', 'Dolly/UltraChat upstream overlap with other datasets not checked', 'CPT-SFT overlap checked separately (check_cpt_overlap.py)']}
    (OUT / 'split_report.json').write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding='utf-8'); print(json.dumps(rep, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8'); main()
