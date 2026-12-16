"""Offline scoring. Requires a complete, hash-checked inference run. No Drive access."""
import argparse
import csv
import json
from pathlib import Path
from collections import Counter
from io import StringIO

import numpy as np
from sklearn.metrics import accuracy_score, jaccard_score, multilabel_confusion_matrix

from infer_dev import (DEST, read_plan, SELECTED, file_sha, require, VERSION, ARMS, CLASSES,
                       SELECTION_SHA, SPLIT_SHA, RAW_SHA, inputs)
from src.evaluate import compute_metrics, decode_predictions

FILENAME = '两种子均值.csv'
COLUMNS = dict(arm='组别', seed='种子', epoch='入选轮', level='阶数', n='图数', exact='全对图数',
               emr='全对率(%)', jaccard='逐图Jaccard均值(%)', fn='漏报标签数', fp='误报标签数',
               fn100='每百图漏报标签数', fp100='每百图误报标签数', combo='组合')
LEVELS = ['低阶', '三阶', '四阶']
SEEDS = [42, 43]


def write_once(path, data):
    if path.exists():
        require(path.read_bytes() == data, 'Output already differs: ' + str(path))
    else:
        with path.open('xb') as f:
            f.write(data)


def sheet(folder, name, header, rows):
    buf = StringIO(newline='')
    w = csv.writer(buf)
    w.writerow(header)
    w.writerows(rows)
    write_once(folder / name, buf.getvalue().encode('utf-8-sig'))


def metric(y, p, high, check=True):
    n = len(y)
    exact = int((y == p).all(1).sum())
    emr = exact / n
    row = dict(n=n, exact=exact, emr=emr*100)
    if check:
        require(compute_metrics(y, p)['emr'] == emr and accuracy_score(y, p) == emr, 'EMR')
    if high:
        y, p = y.astype(bool), p.astype(bool)
        fn, fp = int((y & ~p).sum()), int((p & ~y).sum())
        jac = float(((y & p).sum(1) / (y | p).sum(1)).mean())
        if check:
            cm = multilabel_confusion_matrix(y, p).sum(axis=0)
            require(cm[1, 0] == fn and cm[0, 1] == fp and
                    abs(jaccard_score(y, p, average='samples') - jac) < 1e-12, 'Jaccard or FN/FP')
        row.update(jaccard=jac*100, fn=fn, fp=fp, fn100=100*fn/n, fp100=100*fp/n)
    return row


def label_text(bits):
    return '+'.join(np.array(CLASSES)[bits.astype(bool)]) or '无'


def verified_results(run):
    plan = read_plan(SELECTED)
    done = json.loads((run / 'complete.json').read_bytes())
    files = {'protocol.json','index.npz'} | {f"{j['arm']}_{j['seed']}.npz" for j in plan['jobs']}
    require(done['n'] == 18 and set(done['sha256']) == files, 'incomplete')
    for name, digest in done['sha256'].items():
        require(file_sha(run / name) == digest, name)
    proto = json.loads((run / 'protocol.json').read_bytes())
    require(proto['version'] == VERSION and proto['selection_sha256'] == SELECTION_SHA
            and proto['raw_sha256'] == RAW_SHA and proto['split_sha256'] == SPLIT_SHA
            and proto['split'] == 'standard.val' and not proto['test_used']
            and proto['threshold'] == .5 and proto['mode'] == 'raw' and proto['labels'] == CLASSES,
            'evaluation protocol')
    idx, _ = inputs(plan)
    with np.load(run / 'index.npz', allow_pickle=False) as saved:
        require(all(np.array_equal(saved[k], v) for k, v in idx.items()), 'index reproducibility')
    y = idx['truth']
    order = y.sum(1)
    truth = [label_text(row) for row in y]
    per_map, per_combo, per_model, means = [], [], [], []
    for j in plan['jobs']:
        arm, seed = j['arm'], j['seed']
        model = dict(arm=arm, seed=seed, epoch=j['epoch'])
        with np.load(run / f'{arm}_{seed}.npz', allow_pickle=False) as z:
            require(str(z['weight_sha256']) == j['sha256'] and all(z[k].item() == v for k, v in model.items()), 'identity')
            for prefix in ['', 'low_']:
                p, a = z[prefix+'pred'], z[prefix+'logits']
                require(p.shape == idx[prefix+'truth'].shape and np.array_equal(p, a >= 0)
                        and np.array_equal(p, decode_predictions(a, mode='raw')), 'raw decisions')
            p = z['pred']
            per_model.append(dict(**model, level=LEVELS[0], **metric(idx['low_truth'], z['low_pred'], False)))
        for num in [3,4]:
            mask = order == num
            stats = metric(y[mask], p[mask], True)
            level = LEVELS[num-2]
            per_model.append(dict(**model, level=level, **stats))
            parts = []
            for combo in sorted(set(np.array(truth)[mask])):
                group = np.array(truth) == combo
                sub = metric(y[group], p[group], True, check=False)
                require(sub['n'] == 100, 'combination size')
                parts.append(sub)
                per_combo.append(dict(**model, level=level, combo=combo, **sub))
            for k in ['exact', 'fn', 'fp']:
                require(sum(t[k] for t in parts) == stats[k], 'combination count')
            for k in ['jaccard', 'emr', 'fn100', 'fp100']:
                require(abs(float(np.mean([t[k] for t in parts])) - stats[k]) < 1e-10, 'weighting')
        for sample, k, actual, pred in zip(idx['ids'], order, truth, p):
            estimate = label_text(pred)
            t, a = set(actual.split('+')), set(estimate.split('+')) - {'无'}
            per_map.append([arm, seed, j['epoch'], sample, int(k), actual, estimate, int(t==a),
                            len(t-a), len(a-t), round(len(t&a)/len(t|a), 10)])
    for arm in ARMS:
        for level in LEVELS:
            rows = [r for r in per_model if r['arm'] == arm and r['level'] == level]
            require(sorted(r['seed'] for r in rows) == SEEDS, 'seed pair')
            mean = dict(arm=arm, level=level, n=rows[0]['n'])
            for key in ['emr','jaccard','fn100','fp100']:
                if key in rows[0]:
                    mean[key] = sum(r[key] for r in rows)/2
            means.append(mean)
    require(len(per_model)==54 and len(per_combo)==288 and len(per_map)==28800, 'output shape')
    return means, per_model, per_combo, per_map


def export(run):
    means, per_model, per_combo, per_map = verified_results(run)
    def make_sheet(label, rows, keys):
        def cell(v):
            return f'{v:.8f}' if isinstance(v,float) else v
        sheet(run, label, [COLUMNS[k] for k in keys], [[cell(r.get(k, '')) for k in keys] for r in rows])
    make_sheet(FILENAME, means, ['arm','level','n','emr','jaccard','fn100','fp100'])
    make_sheet('逐模型分阶.csv', per_model, list(COLUMNS)[:-1])
    make_sheet('逐组合.csv', per_combo, list(COLUMNS)[:4] + ['combo'] + list(COLUMNS)[4:-1])
    sheet(run, '高阶逐图.csv', ['组别','种子','入选轮','样本ID','阶数','真实组合','预测组合','全部正确',
                             '漏报标签数','误报标签数','Jaccard(0-1)'], per_map)
    return means, per_model


def unit_tests():
    t = np.array([[1,0,1,0,1,0,1,0]] * 5)
    p = t.copy()
    p[1,6] = 0
    p[2,7] = 1
    p[3,6:8] = [0,1]
    p[4] = 0
    r = metric(t,p,True)
    require(r['exact']==1 and r['emr']==20 and abs(r['jaccard']-63)<1e-9 and
            r['fn']==6 and r['fp']==2 and r['fn100']==120 and r['fp100']==40, 'toy case')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', help='UTC directory name, or check to run toy examples')
    opt = parser.parse_args()
    unit_tests()
    if opt.run != 'check':
        means, _ = export(DEST / '高阶开发评价' / opt.run)
        for row in means:
            print(row)
    print('OK')
