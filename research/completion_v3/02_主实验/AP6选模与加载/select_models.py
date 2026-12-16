"""Select 18 low-order AP6 checkpoints from archived predictions. No model reads here."""
import argparse
import csv
import hashlib
import io
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SRC = json.loads((HERE / 'sources.json').read_text(encoding='utf-8'))
VERSION = SRC['release']
TARGET = PROJECT / '04_数据与模型' / 'Completion_v3' / VERSION / 'AP6'
ARMS = ('L0', 'M', 'C0', 'O', 'C3-20', 'C1', 'C2', 'C3-10', 'C3-30')
JOBS = [f'seed{s}/{a}' for a in ARMS for s in (42, 43)]
LABELS = ['C', 'D', 'EL', 'ER', 'L', 'NF', 'S', 'R']
ACTIVE = [0, 1, 2, 3, 4, 6]
EPS = 1e-8


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_verified(path, expected):
    for i in range(3):
        try:
            raw = path.read_bytes()
            check(digest(raw) == expected, f'SHA-256 differs: {path}')
            return raw
        except OSError:
            if i == 2:
                raise
            time.sleep(1 + i)


def ap(y, z):
    # Count all equal scores at the same threshold, including any tied logits.
    order = np.argsort(-z, kind='stable')
    scores = z[order]
    last = np.flatnonzero(np.r_[scores[1:] != scores[:-1], True])
    tp = np.cumsum(y[order], dtype=np.int64)[last]
    check(tp[-1] > 0, 'No positives in an active class')
    return float(np.sum(np.diff(np.r_[0, tp]) * (tp / (last + 1))) / tp[-1])


def choose(scores):
    a = np.array(scores, dtype=np.float64)
    check(a.shape == (30,) and np.isfinite(a).all() and (a >= 0).all() and
          (a <= 1).all(), 'Invalid 30-epoch curve')
    return int(np.flatnonzero(a.max() - a <= EPS)[0]) + 1


def inputs():
    folder = HERE.parent / 'Colab并行训练' / '交付'
    with zipfile.ZipFile(io.BytesIO(read_verified(folder / SRC['zip'], SRC['zip_sha256']))) as z:
        release = digest(z.read('release.json'))
        check(release[:16] == VERSION, 'Release mismatch')
        with np.load(io.BytesIO(z.read('inputs/low.npz')), allow_pickle=False) as low:
            ids, truth = low['val_ids'], low['vy']
            check(len(ids) == len(set(ids)) == 2102 and truth.shape == (2102, 8) and
                  set(ids).isdisjoint(low['ids']) and (truth.sum(1) <= 2).all() and
                  np.isin(truth, [0, 1]).all(), 'Unexpected validation split')
    return release, ids, truth


def select_job(data_root, job, ref):
    release, ids, truth = ref
    sd, arm = job.split('/')
    seed = int(sd[4:])
    folder = data_root / 'runs' / VERSION / job
    manifest_hash = SRC['complete_sha256'][job]
    doc = json.loads(read_verified(folder / 'complete.json', manifest_hash))
    cfg, hashes, rows = doc['identity'], doc['files'], doc['rows']
    check(cfg['seed'] == seed and cfg['arm'] == arm and cfg['release'] == release and
          cfg['model'] == 'resnet18' and cfg['classes'] == LABELS and cfg['epochs'] == 30 and
          cfg['selection'] == 'low_AP6' and cfg['tie'] == EPS and
          cfg['test_used'] is False and cfg['high_dev_used'] is False and
          len(rows) == 30, f'Run metadata differs: {job}')

    def read_item(name):
        return read_verified(folder / name, hashes[name])

    with np.load(io.BytesIO(read_item('val_index.npz')), allow_pickle=False) as index:
        check(index['labels'].tolist() == LABELS and np.array_equal(index['ids'], ids)
              and np.array_equal(index['truth'], truth), f'Validation rows differ: {job}')
    curve = []
    for e, row in enumerate(rows, 1):
        name = f'validation/epoch_{e:02d}.npz'
        with np.load(io.BytesIO(read_item(name)), allow_pickle=False) as pred:
            check(int(pred['epoch']) == e == row['epoch'] and row['steps'] == 132 * e, name)
            z = pred['logits']
        check(z.shape == truth.shape and np.isfinite(z).all(), name)
        parts = {'ap_' + LABELS[c]: ap(truth[:, c], z[:, c]) for c in ACTIVE}
        score = sum(parts.values()) / len(parts)
        discrepancy = max(abs(row['ap6'] - score), *(abs(row[k] - v) for k, v in parts.items()))
        check(discrepancy <= 1e-10, f'AP discrepancy {job} epoch {e}')
        curve.append(dict(arm=arm, seed=seed, epoch=e, ap6=score, **parts,
                          logged_ap6=row['ap6'], max_metric_error=discrepancy))
    epoch = choose([r['ap6'] for r in curve])
    check(epoch == choose([r['logged_ap6'] for r in curve]), 'Tie result changed')
    for r in curve:
        r['selected'] = int(r['epoch'] == epoch)
    chosen = json.loads(read_item('chosen.json'))
    model = f'epochs/epoch_{epoch:02d}.pth'
    chosen_ref = dict(epoch=epoch, ap6=rows[epoch - 1]['ap6'], path=model,
                      sha256=hashes[model], test_used=False)
    check(chosen_ref == chosen and doc['best'] == rows[epoch - 1], f'Choice changed: {job}')
    run = dict(job=job, arm=arm, seed=seed, epoch=epoch, ap6=chosen['ap6'],
               weight=f'runs/{VERSION}/{job}/{model}', sha256=hashes[model],
               complete_sha256=manifest_hash, train_gpu=rows[epoch - 1]['gpu'])
    return run, curve


def csv_bytes(rows, headers=None):
    buffer = io.StringIO(newline='')
    w = csv.writer(buffer)
    cols = list(rows[0])
    w.writerow(headers or cols)
    w.writerows([[r[k] for k in cols] for r in rows])
    return buffer.getvalue().encode('utf-8-sig')


def commit_once(path, data):
    if path.exists():
        check(path.read_bytes() == data, f'Different file already exists: {path}')
    else:
        with path.open('xb') as f:
            f.write(data)


def main():
    args = argparse.ArgumentParser()
    args.add_argument('--source', type=Path, default=Path('G:/我的云端硬盘/Wafer_Completion_v3'))
    source = args.parse_args().source
    check(set(JOBS) == set(SRC['complete_sha256']), 'Unexpected set of jobs')
    ref = inputs()
    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(lambda job: select_job(source, job, ref), JOBS))
    selected = [r for r, _ in results]
    curves = [row for _, curve in results for row in curve]
    check(len({r['sha256'] for r in selected}) == 18 and len(curves) == 540, 'Incomplete')
    all_scores = csv_bytes(curves)
    manifest = dict(schema=1, release=ref[0], archive=SRC['zip'], archive_sha256=SRC['zip_sha256'],
                    criterion='low_AP6', tie_rule='earliest within 1e-8 of maximum', epsilon=EPS,
                    inputs='stored validation logits', high_dev_used=False, test_used=False,
                    validation_n=2102, validation_split='standard.val orders 0,1,2',
                    model_labels=LABELS, score_labels=[LABELS[i] for i in ACTIVE],
                    curve_sha256=digest(all_scores), jobs=selected)
    encoded = (json.dumps(manifest, indent=2, ensure_ascii=False) + '\n').encode('utf-8')
    TARGET.mkdir(parents=True, exist_ok=True)
    commit_once(TARGET / '低阶AP6逐轮复算.csv', all_scores)
    commit_once(TARGET / 'AP6入选清单.csv', csv_bytes(selected, [
        '任务','组别','种子','入选轮次','低阶验证AP6','权重相对路径','权重SHA256','完成清单SHA256','训练设备']))
    commit_once(TARGET / 'selection.json', encoded)
    for x in selected:
        print(f"{x['job']:16s} {x['epoch']:02d} {x['ap6']:.9f}")
    print('Selection SHA256', digest(encoded))
    print('Max AP error', max(r['max_metric_error'] for r in curves))


if __name__ == '__main__':
    main()
