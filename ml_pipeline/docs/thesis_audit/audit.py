"""Recompute every Chapter 4 / appendix table from a per-image record and diff it against the manuscript.
Usage: audit.py integrity | verify | final | stats <old|final>
"""
import sys, re, os, pathlib
from itertools import combinations
import numpy as np, pandas as pd

R = pathlib.Path(__file__).resolve().parents[3]
S = pathlib.Path(__file__).parent
sys.path.insert(0, str(R))
from ml_pipeline.src.hueview import significance as sig

REC = {'old': S / 'rec_e9cbc92.csv', 'final': R / 'ml_pipeline' / 'results' / 'classification_results_record.csv'}
REG = sig.REGIONS
NAME = sig.REGION_NAME
BINS = sig.BINS
C = [f'SCC-{i}' for i in range(1, 7)]
UT = ['Warm', 'Neutral', 'Cool']
ORDER5 = ['forehead', 'left_cheek', 'right_cheek', 'jawline', 'nose_bridge']


def pc(x):
    return f'{100 * x + 1e-9:.2f}%'


def n_(x):
    return f'{int(x):,}'


def cm(y, p):
    return sig.confusions(y, p, np.arange(len(y))[None, :])[0]


def perclass(y, p):
    m = cm(y, p)
    out = []
    for k in range(6):
        tp = m[k, k]; fp = m[:, k].sum() - tp; fn = m[k].sum() - tp; tn = m.sum() - tp - fp - fn
        pr = tp / (tp + fp) if tp + fp else 0
        rc = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0
        out.append((tp, tn, fp, fn, tp + fn, pr, rc, f1))
    return out


def mets(y, p):
    m = sig.point_metrics(y, p)
    return [m[k] for k in sig.METRICS]


def tables(d):
    y = d.SCC_ground_truth.to_numpy()
    ill = d.illumination_label.to_numpy()
    base = d.baseline_pred.to_numpy()
    hv = d.hv_final.to_numpy()
    reg = {r: d[f'hv_{r}'].to_numpy() for r in REG}
    T = {}
    mst = ['MST 1–2', 'MST 3–4', 'MST 5–6', 'MST 7', 'MST 8–9', 'MST 10']
    T[12] = [[C[k], mst[k], n_((y == k + 1).sum()), pc((y == k + 1).mean())] for k in range(6)]
    T[13] = [[b, n_((ill == b).sum()), pc((ill == b).mean())] for b in BINS]

    def conf(p, mask=None, total=True):
        yy, pp = (y, p) if mask is None else (y[mask], p[mask])
        m = cm(yy, pp)
        rows = [[C[k], *map(n_, m[k]), n_(m[k].sum())] for k in range(6)]
        if total:
            rows.append(['Total', *map(n_, m.sum(0)), n_(m.sum())])
        return rows

    def pct_rows(p):
        pcs = perclass(y, p)
        rows = [[C[k], *map(n_, v[:5]), *map(pc, v[5:])] for k, v in enumerate(pcs)]
        rows.append(['Macro Average', *[pc(np.mean([v[i] for v in pcs])) for i in (5, 6, 7)]])
        return rows

    T[14] = conf(base); T[15] = pct_rows(base); T[17] = conf(hv); T[18] = pct_rows(hv)
    for tno, p in ((16, base), (19, hv)):
        T[tno] = [[b, n_((ill == b).sum()), *map(pc, mets(y[ill == b], p[ill == b]))] for b in BINS]
        T[tno].append(['Overall', n_(len(y)), *map(pc, mets(y, p))])
    T[20] = []; T[62] = []
    for b in BINS + ['Overall']:
        msk = np.ones(len(y), bool) if b == 'Overall' else ill == b
        a, h = mets(y[msk], base[msk]), mets(y[msk], hv[msk])
        for i, m in enumerate(sig.METRICS):
            dd = 100 * (h[i] - a[i])
            T[20].append([b, sig.PRETTY[m], pc(a[i]), pc(h[i]), f'{dd:+.2f}'])
            if b != 'Overall':
                T[62].append([b, sig.PRETTY[m], pc(a[i]), pc(h[i]), f'{dd:+.2f} pp', f'{100 * (h[i] - a[i]) / a[i]:+.2f}%'])
    rm = {r: mets(y, reg[r]) for r in REG}
    srt = sorted(REG, key=lambda r: -rm[r][0])
    T[21] = [['Full Face (whole-face classifier)' if r == 'full_face' else NAME[r], *map(pc, rm[r])] for r in srt]
    T[21].append(['Final (majority vote of all six)', *map(pc, mets(y, hv))])
    pcr = {r: perclass(y, reg[r]) for r in REG}
    T[22] = [[C[k], *[pc(pcr[r][k][7]) for r in REG]] for k in range(6)]
    T[22].append(['SCC-6 Recall', *[pc(pcr[r][5][6]) for r in REG]])
    pb = [sig.paired_counts(y[ill == b], base[ill == b], hv[ill == b]) for b in BINS]
    keys = ['both_correct', 'a_only', 'b_only', 'both_incorrect', 'total']
    lab23 = ['Both correct', 'Baseline correct, ChroLumi incorrect (b)', 'Baseline incorrect, ChroLumi correct (c)', 'Both incorrect', 'Total']
    lab51 = ['Both Baseline and ChroLumi Correct', 'Baseline Correct, ChroLumi Incorrect', 'Baseline Incorrect, ChroLumi Correct', 'Both Baseline and ChroLumi Incorrect', 'Total Test Images in Bin']
    T[23] = [[l, *[n_(p_[k]) for p_ in pb]] for l, k in zip(lab23, keys)]
    T[51] = [[l, *[n_(p_[k]) for p_ in pb]] for l, k in zip(lab51, keys)]
    T[27] = []
    for b in BINS:
        for r in REG:
            T[27].append([NAME[r], *map(pc, mets(y[ill == b], reg[r][ill == b]))])
    T[50] = T[27]

    def pair_row(msk, a, b):
        p_ = sig.paired_counts(y[msk], reg[a][msk], reg[b][msk])
        return [f'{NAME[a]} vs. {NAME[b]}', *[n_(p_[k]) for k in keys]]

    allm = np.ones(len(y), bool)
    T[52] = [pair_row(allm, a, b) for a, b in combinations(REG, 2)]
    T[53] = [[bn, *pair_row(ill == bn, a, b)] for bn in BINS for a, b in combinations(REG, 2)]
    for tno, p, bn in [(33, base, 'Low'), (34, base, 'Medium'), (35, base, 'High'), (36, hv, 'Low'), (37, hv, 'Medium'), (38, hv, 'High')]:
        T[tno] = conf(p, ill == bn, total=False)
    T[39] = []
    for mn, p in (('Baseline RGB', base), ('ChroLumi', hv)):
        for b in BINS:
            for k, v in enumerate(perclass(y[ill == b], p[ill == b])):
                T[39].append([mn, b, C[k], *map(n_, v[:5]), *map(pc, v[5:])])
    T[40] = [[b, mn, *map(pc, mets(y[ill == b], p[ill == b]))] for b in BINS
             for mn, p in (('Baseline RGB Model', base), ('ChroLumi Framework', hv))]
    for tno, r in zip(range(42, 48), REG):
        T[tno] = conf(reg[r], total=False)
    T[48] = [[NAME[r], C[k], *map(n_, v[:5]), *map(pc, v[5:])] for r in REG for k, v in enumerate(pcr[r])]
    T[49] = [['Full Face (Whole Face Classifier)' if r == 'full_face' else NAME[r], *map(pc, rm[r])] for r in REG]
    T[63] = [[NAME[r], *map(pc, rm[r])] for r in REG]
    T[63].append(['Best Region', *[NAME[max(REG, key=lambda r: rm[r][i])] for i in range(4)]])
    T[63].append(['Worst Region', *[NAME[min(REG, key=lambda r: rm[r][i])] for i in range(4)]])
    a, h = mets(y, base), mets(y, hv)
    T[64] = [[sig.PRETTY[m], pc(a[i]), pc(h[i]), f'{100 * (h[i] - a[i]):+.2f} pp', f'{100 * (h[i] - a[i]) / a[i]:+.2f}%'] for i, m in enumerate(sig.METRICS)]
    bu, hu = d.baseline_undertone.to_numpy(), d.hv_majority_undertone.to_numpy()

    def cell(x, msk):
        return f'{n_((x[msk] == u_).sum())} ({pc((x[msk] == u_).mean())})' if False else None

    def cnt(x, msk, u):
        return int((x[msk] == u).sum())

    masks = [(C[k], y == k + 1) for k in range(6)] + [('Total', allm)]
    T[30] = [[l, *[f'{n_(cnt(x, m, u))} ({pc(cnt(x, m, u) / m.sum())})' for x in (bu, hu) for u in UT]] for l, m in masks]
    ru = {r: d[f'hv_{r}_undertone'].fillna('').to_numpy() for r in ORDER5}
    T[31] = [[NAME[r], *[f'{n_(cnt(ru[r], allm, u))} ({pc(cnt(ru[r], allm, u) / len(y))})' for u in UT]] for r in ORDER5]

    def by_row(l, x, m):
        c = [cnt(x, m, u) for u in UT]
        tot = int(m.sum())
        return [l, *map(n_, c), n_(tot), *[pc(v / tot) for v in c]]

    T[66] = [by_row(l, hu, m) for l, m in masks]
    T[68] = [by_row(l, bu, m) for l, m in masks]
    T[67] = [by_row(NAME[r], ru[r], allm) for r in ORDER5]
    pooled = np.concatenate([ru[r] for r in ORDER5])
    T[67].append(by_row('Total', pooled, np.ones(len(pooled), bool)))
    agree = bu == hu
    five = np.all([ru[r] == ru['forehead'] for r in ORDER5], axis=0) & (ru['forehead'] != '')
    T[69] = [[l, n_(m.sum()), n_(agree[m].sum()), pc(agree[m].mean()), n_(five[m].sum()), pc(five[m].mean())] for l, m in masks]
    return T


def norm(cells):
    out = []
    for c in cells:
        c = c.replace('\\', '').replace('−', '-').replace('–', '-').replace('+', '').replace('pp', '')
        c = re.sub(r'[%,\s]', '', c).lower()
        if c:
            out.append(c)
    if out and re.match(r'(low|medium|high)\(\d+\)$', out[0]):
        out = out[1:]
    return tuple(out)


def manuscript_tables():
    lines = (S / 'c.md').read_text(encoding='utf-8').split('\n')
    start = next(i for i, l in enumerate(lines) if l.startswith('# CHAPTER 4'))
    marks = []
    for i in range(start, len(lines)):
        m = re.match(r'^(?:#\s*)?Table (\d+)\b(?!.*present)', lines[i])
        if m and len(lines[i]) < 200:
            marks.append((i, int(m.group(1))))
    out = {}
    for j, (i, t) in enumerate(marks):
        end = marks[j + 1][0] if j + 1 < len(marks) else len(lines)
        out.setdefault(t, []).extend(norm(l.split('|')) for l in lines[i:end] if l.startswith('|'))
    return out


def md(rows):
    return '\n'.join('|' + '|'.join(r) + '|' for r in rows)


def verify():
    exp = tables(pd.read_csv(REC['old']))
    got = manuscript_tables()
    tot = bad = 0
    for t in sorted(exp):
        have = set(got.get(t, []))
        miss = [r for r in exp[t] if norm(r) not in have]
        tot += len(exp[t]); bad += len(miss)
        print(f'Table {t}: {len(exp[t]) - len(miss)}/{len(exp[t])} rows match')
        for r in miss[:6]:
            key = norm(r)[0]
            near = [g for g in got.get(t, []) if g and g[0] == key]
            print('   expected', norm(r)); print('   manuscript', near[:2])
    print('TOTAL rows', tot, 'mismatched', bad)


def final():
    d, o = pd.read_csv(REC['final']), pd.read_csv(REC['old'])
    T, O = tables(d), tables(o)
    got = manuscript_tables()
    with open(S / 'final_tables.md', 'w', encoding='utf-8') as f:
        for t in sorted(T):
            have = set(got.get(t, []))
            ch = [r for r in T[t] if norm(r) not in have]
            print(f'Table {t}: {len(ch)}/{len(T[t])} rows differ from manuscript')
            f.write(f'\n### Table {t}\n{md(T[t])}\n')
    y = d.SCC_ground_truth.to_numpy(); b = d.baseline_pred.to_numpy(); h = d.hv_final.to_numpy(); ill = d.illumination_label.to_numpy()
    B, H = cm(y, b), cm(y, h)
    print('narrative: base correct', B.trace(), 'chro correct', H.trace(), 'gain', H.trace() - B.trace())
    print('base col totals', B.sum(0), 'chro col totals', H.sum(0))
    print('base 2->1', B[1, 0], '4->5', B[3, 4], '6->5', B[5, 4], 'chro 2->1', H[1, 0], '2->3', H[1, 2], '5->6', H[4, 5], '4->6', H[3, 5])
    m = ill == 'High'
    print('High: base correct', (b[m] == y[m]).sum(), 'chro', (h[m] == y[m]).sum(), 'base pred 4/5', np.isin(b[m], [4, 5]).sum(), 'base pred6', (b[m] == 6).sum())
    for r in REG:
        M = cm(y, d[f'hv_{r}'].to_numpy())
        print(r, 'pred totals', M.sum(0), 'SCC6 tp', M[5, 5], '6->5', M[5, 4], '5->4', M[4, 3], '5->6', M[4, 5], 'recall5 %.2f' % (100 * M[4, 4] / M[4].sum()))
    for rec_name, x in (('old', o), ('final', d)):
        print(rec_name, 'pred changed vs old:', {c: int((x[c].to_numpy() != o[c].to_numpy()).sum()) for c in ['baseline_pred', 'hv_final'] + [f'hv_{r}' for r in REG]})


def integrity():
    d = pd.read_csv(REC['final'])
    print('rows', len(d), 'unique files', d.filename.nunique(), 'nulls', int(d.drop(columns=[c for c in d if c.endswith('_hue')]).isna().sum().sum()))
    P = np.stack([d[[f'hv_{r}_p{i}' for i in range(1, 7)]].to_numpy() for r in REG], 1)
    for k, r in enumerate(REG):
        print(r, 'argmax mismatches', int((P[:, k].argmax(1) + 1 != d[f'hv_{r}']).sum()), 'softmax sum max err %.1e' % abs(P[:, k].sum(1) - 1).max())
    votes = np.zeros((len(d), 6))
    np.add.at(votes, (np.arange(len(d))[:, None], P.argmax(2)), 1)
    mean = P.mean(1); tied = (votes == votes.max(1, keepdims=True)).sum(1) > 1
    mean[votes < votes.max(1, keepdims=True)] = -np.inf
    print('final vote mismatches', int((mean.argmax(1) + 1 != d.hv_final).sum()), 'tied images', int(tied.sum()))
    for r in ORDER5:
        h = d[f'hv_{r}_hue']; sg = h.where(h <= 180, h - 360)
        lab = np.where(sg > 65, 'Warm', np.where(sg < 55, 'Cool', 'Neutral'))
        ok = h.notna()
        print(r, 'undertone mismatches', int((lab[ok] != d[f'hv_{r}_undertone'][ok]).sum()), 'missing hue', int((~ok).sum()))
    P_ = R / 'ml_pipeline/data/processed'
    for tag in ('', '_verified', '_hueview_usable'):
        fs = {s: pd.read_csv(P_ / f'{s}{tag}.csv') for s in ('train', 'val', 'test')}
        cols = list(fs['train'].columns)
        print('splits', tag or 'raw', {s: len(v) for s, v in fs.items()}, 'cols', cols)
        pid = next((c for c in cols if 'person' in c.lower()), None)
        fn = next(c for c in cols if 'file' in c.lower())
        for a, b in combinations(fs, 2):
            msg = f'  {a}/{b} shared files {len(set(fs[a][fn]) & set(fs[b][fn]))}'
            if pid:
                msg += f' shared persons {len(set(fs[a][pid]) & set(fs[b][pid]))}'
            print(msg)
        if pid:
            allp = pd.concat(fs.values())
            print('  persons total', allp[pid].nunique(), 'test persons', fs['test'][pid].nunique(), 'largest test person', fs['test'][pid].value_counts().iloc[0])
        if tag == '_hueview_usable':
            tf = set(fs['test'][fn].map(lambda s: s.replace('\\', '/').split('/')[-1]))
            rf = set(d.filename.map(lambda s: s.split('/')[-1]))
            print('  record files not in test split', len(rf - tf), 'test split not in record', len(tf - rf))
    m = pd.read_csv(P_ / 'manifest.csv')
    print('manifest rows', len(m), list(m.columns))
    lum = pd.read_csv(P_ / 'step2_luminance.csv')
    print('luminance rows', len(lum), list(lum.columns))
    lc = next(c for c in lum.columns if 'file' in c.lower())
    key = lambda s: '/'.join(str(s).replace('\\', '/').split('/')[-2:])
    j = d.assign(k=d.filename.map(key)).merge(lum.assign(k=lum[lc].map(key)).drop_duplicates('k'), on='k', how='inner')
    exp = np.where(j.mean_y < 104.37, 'Low', np.where(j.mean_y <= 167.66, 'Medium', 'High'))
    print('illumination label check: matched', len(j), 'mismatches', int((exp != j.illumination_label_x if 'illumination_label_x' in j else exp != j.illumination_label).sum()))
    cov = pd.read_csv(P_ / 'phase7_4_full_coverage_stats.csv')
    print('coverage cols', list(cov.columns), len(cov))
    cf = next(c for c in cov.columns if 'file' in c.lower())
    tk = set(d.filename.map(key))
    cov = cov[cov[cf].map(key).isin(tk)]
    for c in cov.columns:
        if 'status' in c.lower() or 'region' == c.lower():
            print(c, cov[c].value_counts().to_dict())
    rc = next((c for c in cov.columns if c.lower() == 'region'), None)
    sc = next((c for c in cov.columns if 'status' in c.lower()), None)
    if rc and sc:
        print((pd.crosstab(cov[rc], cov[sc], normalize='index') * 100).round(1).to_string())


def stats(which):
    d = pd.read_csv(REC[which])
    y = d.SCC_ground_truth.to_numpy(); ill = d.illumination_label.to_numpy()
    base = d.baseline_pred.to_numpy(); hv = d.hv_final.to_numpy()
    reg = {r: d[f'hv_{r}'].to_numpy() for r in REG}
    sig.FAMILY_SIZE.update({'H03bin': 45})
    rng = np.random.default_rng(42)
    rows, omni = [], []
    for b in BINS:
        m = ill == b
        r_, _, _ = sig.compare(y[m], base[m], hv[m], 'H01', 10000, rng, 'Baseline', 'ChroLumi', b, None)
        rows += r_
    # Region pairs: Delta = A - B, so pass B first (compare returns second - first).
    for fam, strata in (('H02', ['All']), ('H03bin', BINS)):
        for b in strata:
            m = np.ones(len(y), bool) if b == 'All' else ill == b
            q, p = sig.cochrans_q(np.stack([reg[r][m] == y[m] for r in REG], 1).astype(int))
            omni.append({'family': fam, 'stratum': b, 'n': int(m.sum()), 'Q': q, 'p': p})
            for a, c in combinations(REG, 2):
                r_, _, _ = sig.compare(y[m], reg[c][m], reg[a][m], fam, 10000, rng, NAME[c], NAME[a], b, None)
                pcn = sig.paired_counts(y[m], reg[a][m], reg[c][m])
                for x in r_:
                    x['pair'] = f'{NAME[a]} vs. {NAME[c]}'
                    if x['metric'] == 'accuracy':
                        x['statistic'] = f"b = {pcn['a_only']}, c = {pcn['b_only']}"
                rows += r_
            print(which, fam, b, 'done', flush=True)
    pd.DataFrame(rows).to_csv(S / f'stats_{which}.csv', index=False)
    pd.DataFrame(omni).to_csv(S / f'omni_{which}.csv', index=False)
    print(pd.DataFrame(omni).to_string())


if __name__ == '__main__':
    {'integrity': integrity, 'verify': verify, 'final': final}.get(sys.argv[1], lambda: stats(sys.argv[2]))()
