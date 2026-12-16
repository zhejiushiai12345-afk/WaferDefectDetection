"""Re-select from 30 archived low-validation predictions per run. No high-order data used here."""
import argparse
import csv
import io
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DRIVE = Path('G:/我的云端硬盘/Wafer_Completion_v3')
sys.path.insert(0, str(HERE.parent / 'AP6选模与加载'))
import select_models as ap
from select_models import check, digest, read_verified

AP_SHA = '997a1aa8b46e5a07dcc597d3e3dd98643dfea9819c79c79ee21483fb1a72c6cf'
OUT = ap.TARGET.parent / '低阶EMR选模对照'
THRESHOLDS = [0.40, 0.50, 0.60]


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def save_new(path, data):
    if path.exists():
        check(path.read_bytes() == data, f'Different output already exists at {path}')
        return
    with path.open('xb') as f:
        f.write(data)


def write_json(path, obj):
    save_new(path, json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False).encode())


def write_csv(path, headings, rows):
    out = io.StringIO(newline='')
    w = csv.writer(out)
    w.writerow(headings)
    w.writerows(rows)
    save_new(path, out.getvalue().encode('utf-8-sig'))


def select_one(base, ref, job):
    release, ids, y = ref
    key = job['job']
    folder = base / 'runs' / ap.VERSION / key
    check(job['complete_sha256'] == ap.SRC['complete_sha256'][key], 'training pointer')
    doc = json.loads(read_verified(folder / 'complete.json', job['complete_sha256']))
    cfg, hashes, rows = doc['identity'], doc['files'], doc['rows']
    check(cfg['release'] == release and cfg['model'] == 'resnet18' and cfg['classes'] == ap.LABELS
          and cfg['arm'] == job['arm'] and cfg['seed'] == job['seed']
          and not cfg['test_used'] and not cfg['high_dev_used'] and cfg['epochs']==len(rows)==30
          and doc['best']['epoch']==job['epoch'] and doc['best']['ap6']==job['ap6'], key)
    with np.load(io.BytesIO(read_verified(folder/'val_index.npz', hashes['val_index.npz'])),
                 allow_pickle=False) as idx:
        check(idx['labels'].tolist() == ap.LABELS and np.array_equal(ids, idx['ids'])
              and np.array_equal(y, idx['truth']), 'validation IDs or labels')
    counts = []
    for epoch, row in enumerate(rows, 1):
        fn = f'validation/epoch_{epoch:02d}.npz'
        with np.load(io.BytesIO(read_verified(folder/fn, hashes[fn])), allow_pickle=False) as f:
            z = f['logits']
            check(int(f['epoch']) == row['epoch'] == epoch and row['steps'] == 132*epoch and
                  z.shape == y.shape and np.isfinite(z).all(), fn)
        prob = expit(z.astype(np.float64)).astype(np.float32)
        hard = prob >= 0.5
        check(np.array_equal(hard, z >= 0), 'logit rounding at threshold')
        n = int(np.all(hard == y, axis=1).sum())
        check(n == len(y) - int(np.count_nonzero(np.any((z >= 0) != y, axis=1))), 'exact count')
        counts.append(n)
    winners = [i+1 for i,n in enumerate(counts) if n==max(counts)]
    chosen = winners[0]
    check(chosen == np.argmax(counts)+1, 'earliest tie')
    path = f'epochs/epoch_{chosen:02d}.pth'
    orig = job['epoch']
    check(job['sha256'] == hashes[f'epochs/epoch_{orig:02d}.pth'], 'original hash')
    item = dict(job=key, arm=job['arm'], seed=job['seed'], epoch=chosen, ap_epoch=orig,
                low_exact=counts[chosen-1], ap_low_exact=counts[orig-1], tied_epochs=winners,
                weight=f'runs/{ap.VERSION}/{key}/{path}', sha256=hashes[path],
                complete_sha256=job['complete_sha256'],
                low_archive_sha256=hashes[f'validation/epoch_{chosen:02d}.npz'])
    print(f'{key:16} {orig:2} -> {chosen:2}   {counts[orig-1]} -> {counts[chosen-1]}   ties {winners}', flush=True)
    return item, [[job['arm'],job['seed'],i,n,100*n/len(ids),i==orig,i==chosen,n==max(counts)]
                  for i,n in enumerate(counts,1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--drive', type=Path, default=DRIVE)
    args = parser.parse_args()
    plan = json.loads(read_verified(ap.TARGET/'selection.json', AP_SHA))
    check([j['job'] for j in plan['jobs']] == ap.JOBS and plan['criterion']=='low_AP6'
          and not plan['test_used'] and not plan['high_dev_used'], 'AP6 plan')
    ref = ap.inputs()
    check(ref[0] == plan['release'], 'release')
    started = utc()
    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(lambda j: select_one(args.drive, ref, j), plan['jobs']))
    jobs, curves = zip(*results)
    check(len(jobs)==18 and sum(map(len,curves))==540, 'incomplete')
    dest = OUT / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    dest.mkdir(parents=True, exist_ok=False)
    write_csv(dest/'低阶逐轮.csv', ['组别','种子','轮次','全对数','低阶EMR(%)','AP6入选','EMR入选','EMR最高'],
              [row for curve in curves for row in curve])
    write_csv(dest/'选轮对照.csv', ['组别','种子','AP6轮','EMR轮','原全对数','新全对数','全对增加','所有并列最高轮','入选权重SHA256'],
              [[j['arm'],j['seed'],j['ap_epoch'],j['epoch'],j['ap_low_exact'],j['low_exact'],
                j['low_exact']-j['ap_low_exact'],' / '.join(map(str,j['tied_epochs'])),j['sha256']] for j in jobs])
    frozen = dict(started=started, locked=utc(), release=plan['release'], selection='low_EMR',
                  split='standard.val orders 0,1,2', count=2102, labels=ap.LABELS,
                  threshold=0.5, mode='raw', tie='earliest maximum exact count among 30 epochs',
                  high_dev_used_for_selection=False, test_used=False, ap_selection_sha256=AP_SHA,
                  sensitivity_only_on_fixed_checkpoints=THRESHOLDS, selector_sha256=digest(Path(__file__).read_bytes()),
                  source_sha256=digest(Path(ap.__file__).read_bytes()),
                  curve_sha256=digest((dest/'低阶逐轮.csv').read_bytes()), jobs=jobs)
    write_json(dest/'selection.json',frozen)
    print('FROZEN', dest.name, digest((dest/'selection.json').read_bytes()),
          'CHANGED', sum(j['epoch']!=j['ap_epoch'] for j in jobs),flush=True)


if __name__ == '__main__':
    main()
