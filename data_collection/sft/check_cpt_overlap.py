"""CPT <-> SFT overlap check (read-only). 10-word shingles with consistent 1-in-4 sampling applied to both sides.
An SFT record is 'substantially overlapping' a CPT split if >=30% of its sampled shingles (min 3) occur there.
Writes data/sft/final/cpt_overlap_report_<splits>.json and cpt_overlap_flagged_<splits>.jsonl. Not a semantic check."""
import argparse, collections, json, sys, time
from pathlib import Path
K, MOD, THRESH = 10, 4, 0.30
FINAL = Path('data/sft/final')


def shingles(text):
    w = [hash(x) for x in text.split()]
    return {h for h in (hash(tuple(w[i:i + K])) for i in range(len(w) - K + 1)) if h % MOD == 0}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--cpt', nargs='+', default=['val', 'test']); a = ap.parse_args()
    sft = []
    for sp in ('train', 'val', 'test'):
        for l in (FINAL / f'{sp}.jsonl').open(encoding='utf-8'):
            r = json.loads(l); sft.append((r['uid'], sp, shingles(r['messages'][0]['content'] + '\n' + r['messages'][1]['content'])))
    index = collections.defaultdict(list)
    for i, (_, _, sh) in enumerate(sft):
        for h in sh: index[h].append(i)
    rep = {'k_words': K, 'sampling': f'1 in {MOD}', 'threshold': THRESH, 'sft_records': len(sft),
           'records_with_too_few_shingles(<3, not checkable)': sum(len(s) < 3 for _, _, s in sft), 'cpt': {}}
    flagged = {}
    for cs in a.cpt:
        t0 = time.time(); hits = collections.Counter(); docs = 0
        for l in (Path('data/mixed_cpt') / f'{cs}.jsonl').open(encoding='utf-8'):
            docs += 1; seen = set()
            for h in shingles(json.loads(l)['text']):
                for i in index.get(h, ()):
                    hits[i] += 1
            if docs % 20000 == 0: print(cs, docs, f'{time.time()-t0:.0f}s', flush=True)
        by = collections.Counter(); subst = collections.Counter()
        for i, c in hits.items():
            uid, sp, sh = sft[i]; by[sp] += 1
            if len(sh) >= 3 and c / len(sh) >= THRESH: subst[sp] += 1; flagged.setdefault(uid, {'uid': uid, 'sft_split': sp, 'cpt_hits': {}})['cpt_hits'][cs] = round(c / len(sh), 3)
        rep['cpt'][cs] = {'cpt_documents': docs, 'sft_records_with_any_shared_shingle_by_sft_split': dict(by), 'sft_records_substantial_overlap_by_sft_split': dict(subst)}
        print(cs, rep['cpt'][cs], flush=True)
    rep['flagged_total'] = len(flagged)
    name = '_'.join(a.cpt)
    (FINAL / f'cpt_overlap_report_{name}.json').write_text(json.dumps(rep, indent=2), encoding='utf-8')
    with (FINAL / f'cpt_overlap_flagged_{name}.jsonl').open('w', encoding='utf-8') as f:
        for v in flagged.values(): f.write(json.dumps(v) + '\n')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8'); main()
