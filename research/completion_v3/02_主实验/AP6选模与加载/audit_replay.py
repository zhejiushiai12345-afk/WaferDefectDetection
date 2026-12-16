"""Compare a completed low-order replay with the original 18 saved predictions.

Only previously saved scores, split metadata and hashes are read. No weights,
high-order records or test records are opened by this collector.
"""
import argparse
import csv
import io
import json
from pathlib import Path
import numpy as np

import select_models as sel

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = Path('G:/我的云端硬盘/Wafer_Completion_v3')
PIN = '997a1aa8b46e5a07dcc597d3e3dd98643dfea9819c79c79ee21483fb1a72c6cf'


def compare(ids, truth, ref, z):
    sel.check(ref.shape == z.shape == (2102, 8) and np.isfinite(z).all(), 'Logit schema')
    change = np.abs(z.astype('float64') - ref.astype('float64'))
    flips = np.any((ref >= 0) != (z >= 0), axis=1)
    ap6 = lambda data: sum(sel.ap(truth[:, j], data[:, j]) for j in sel.ACTIVE) / 6
    orig = ap6(ref)
    new = ap6(z)
    exact = z.dtype == ref.dtype and z.tobytes() == ref.tobytes()
    close = bool(np.all(change <= 1e-4 + 1e-5 * np.abs(ref.astype('float64'))))
    label = 'exact' if exact else ('close' if close and not flips.any() and
                                    abs(orig - new) <= 1e-8 else 'review')
    return dict(status=label, original_ap6=orig, replay_ap6=new, max_abs_logit=float(change.max()),
                mean_abs_logit=float(change.mean()), changed_at_half=int(flips.sum())), ids[flips].tolist()


def audit(run, base):
    plan = json.loads(sel.read_verified(sel.TARGET / 'selection.json', PIN))
    release, ids, truth = sel.inputs()
    summary = json.loads((run / 'summary.json').read_bytes())
    script = sel.digest((HERE / 'verify_selected.py').read_bytes())
    sel.check(summary['selection_sha256'] == PIN and summary['replay_script_sha256'] == script
              and summary['release'] == release and summary['run_id'] == run.name
              and not summary['errors'] and not summary['test_used'] and not summary['high_dev_used']
              and summary['selection_changed'] is False and summary['verified'] == 18
              and len(summary['rows']) == 18 and summary['atol'] == 1e-4 and summary['rtol'] == 1e-5,
              'Incomplete or different run')
    sel.read_verified(run/'replay.csv', summary['files']['replay.csv'])
    result = []
    for job, logged in zip(plan['jobs'], summary['rows']):
        key = job['job']
        e = job['epoch']
        sel.check(logged['weight_sha256'] == job['sha256'] and logged['epoch'] == e
                  and logged['arm'] == job['arm'] and logged['seed'] == job['seed'], key)
        folder = base / 'runs' / sel.VERSION / key
        doc = json.loads(sel.read_verified(folder/'complete.json', job['complete_sha256']))
        src = f'validation/epoch_{e:02d}.npz'
        with np.load(io.BytesIO(sel.read_verified(folder/src, doc['files'][src])), allow_pickle=False) as orig:
            sel.check(int(orig['epoch']) == e, key)
            ref = orig['logits']
        outname = key.replace('/', '_') + '.npz'
        raw = sel.read_verified(run/outname, summary['files'][outname])
        with np.load(io.BytesIO(raw), allow_pickle=False) as replay:
            sel.check(replay['sha256'].item() == job['sha256'] and int(replay['epoch']) == e and
                      replay['labels'].tolist() == sel.LABELS and np.array_equal(ids, replay['ids']), key)
            stat, flips = compare(ids, truth, ref, replay['logits'])
        sel.check(abs(stat['original_ap6'] - job['ap6']) <= 1e-10 and
                  logged['status'] == stat['status'] and summary['changed_ids_at_half'][key] == flips and
                  all(abs(logged[col] - stat[col]) < 1e-10 for col in stat if col != 'status'), key)
        result.append(dict(arm=job['arm'], seed=job['seed'], epoch=e, **stat))
    counts = {k:sum(r['status']==k for r in result) for k in ('exact','close','review')}
    sel.check(counts == summary['counts'], 'Count discrepancy')
    record = sel.TARGET / '核验记录' / run.name
    record.mkdir(parents=True, exist_ok=True)
    sel.commit_once(record / '复跑对照.csv', sel.csv_bytes(result, [
        '组别','种子','入选轮次','结果','原低阶AP6','复跑低阶AP6','最大输出绝对差','平均输出绝对差','零点两侧判定变化图数']))
    sel.commit_once(record / 'summary.json', (run/'summary.json').read_bytes())
    print(json.dumps(dict(counts=counts, total_logits=len(result)*2102*8,
                          max_abs_logit=max(r['max_abs_logit'] for r in result),
                          max_abs_ap6=max(abs(r['replay_ap6']-r['original_ap6']) for r in result),
                          changed=sum(r['changed_at_half'] for r in result),
                          output=str(record)), ensure_ascii=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path, help='Directory containing summary.json from verify_selected.py')
    p.add_argument('--base', type=Path, default=DEFAULT_ROOT)
    args = p.parse_args()
    audit(args.run, args.base)
