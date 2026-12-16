"""Evaluate the fixed 18 AP6 selections on unique high-order standard.val maps.
Read the low-order reference from the original selected validation output.
No training, threshold search, reselection, or test evaluation.
"""
import argparse
import hashlib
import io
import json
import os
import platform
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPO = ROOT / '03_代码与复现/WaferDefectDetection'
DATA = ROOT / '04_数据与模型'
LANES = HERE.parent / 'Colab并行训练'
REPLAY = HERE.parent / 'AP6选模与加载'
os.environ.update(WAFER_DRIVE_DIR=str(DATA), WAFER_CACHE_DIR=str(DATA))
sys.path[:0] = [str(REPO), str(REPLAY)]
from verify_selected import (ARMS, CLASSES, SELECTION_SHA, VERSION, load_selected,
                             read_plan, require, sha, verified)
from src.dataset import encode, hash_wafer
from src.evaluate import decode_predictions
from src.model import build_model

DEST = DATA / 'Completion_v3' / VERSION / 'AP6'
SELECTED = DEST / 'selection.json'
RAW = DATA / 'data/raw.npz'
SPLIT = REPO / 'splits/standard.json'
RAW_SHA = '03c886504193eb532180811a2c5d57b169614623ad1bb11da51b30fe8b5df5c9'
SPLIT_SHA = 'd817d9e495a20a22a9cf327fd9ab6063f66739bbed6a1f0c2319531208b8bfd3'
BATCH = 64


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def file_sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dump(path, obj):
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def inputs(plan):
    archive = LANES / '交付' / plan['archive']
    with ZipFile(io.BytesIO(verified(archive, plan['archive_sha256']))) as z:
        release = z.read('release.json')
        require(sha(release) == plan['release'], 'release mismatch')
        files = json.loads(release)['files']
        for name, digest in files.items():
            if name.startswith('src/'):
                require(file_sha(REPO / name) == digest, 'source mismatch ' + name)
    val = json.loads(verified(SPLIT, SPLIT_SHA))['val_ids']
    require(len(val) == len(set(val)) == 3802, 'standard.val')
    with np.load(io.BytesIO(verified(RAW, RAW_SHA)), allow_pickle=False) as z:
        ix = {str(k): i for i, k in enumerate(z['sample_ids'])}
        take = [ix[k] for k in val]
        w, y, h = [z[k][take] for k in ('wafers', 'y', 'matrix_hashes')]
    require(np.isin(y, [0, 1]).all() and y.shape == (3802, 8), 'validation labels')
    require([hash_wafer(a) for a in w] == h.tolist(), 'matrix hashes')
    orders = y.sum(1).astype(int)
    require(np.bincount(orders).tolist() == [100, 702, 1300, 1300, 400], 'orders')
    low = np.flatnonzero(orders <= 2)
    seen, duplicate = {}, []
    for i in np.flatnonzero(orders >= 3):
        if h[i] in seen:
            k = seen[h[i]]
            require(np.array_equal(y[i], y[k]) and np.array_equal(w[i], w[k]), 'conflicting duplicate')
            duplicate.append([val[i], val[k]])
        else:
            seen[h[i]] = i
    high = np.array(list(seen.values()))
    require(Counter(orders[high]) == {3: 1200, 4: 400} and len(duplicate) == 100, 'high counts')
    require(Counter(Counter(map(tuple, y[high])).values()) == {100: 16}, 'combinations')
    lowids = np.array(val)[low]
    with np.load(io.BytesIO(verified(LANES / 'inputs/low.npz', files['inputs/low.npz'])),
                 allow_pickle=False) as bank:
        require(np.array_equal(lowids, bank['val_ids']) and np.array_equal(y[low], bank['vy'])
                and np.array_equal(w[low], bank['vw']), 'low reference')
        require(set(val).isdisjoint(bank['ids']) and set(seen).isdisjoint(h[low])
                and set(seen).isdisjoint(map(hash_wafer, bank['w'])), 'overlap with low inputs')
    common = dict(ids=np.array(val)[high], truth=y[high].astype(np.uint8), matrix_sha=h[high],
                  labels=np.array(CLASSES), low_ids=lowids, low_truth=y[low].astype(np.uint8),
                  duplicate_to_kept=np.asarray(duplicate))
    return common, w[high]


def evaluate(base, plan, job, net, x, common):
    group, seed, epoch = job['arm'], job['seed'], job['epoch']
    key = f'seed{seed}/{group}'
    run = base / 'runs' / VERSION / key
    doc = json.loads(verified(run / 'complete.json', job['complete_sha256']))
    cfg, digests = doc['identity'], doc['files']
    fn = f'epochs/epoch_{epoch:02d}.pth'
    require(key == job['job'] and cfg['arm'] == group and cfg['seed'] == seed
            and cfg['release'] == plan['release'] and cfg['classes'] == CLASSES
            and cfg['model'] == 'resnet18' and cfg['selection'] == 'low_AP6'
            and not cfg['test_used'] and not cfg['high_dev_used']
            and doc['best']['epoch'] == epoch and doc['best']['ap6'] == job['ap6']
            and job['weight'] == f'runs/{VERSION}/{key}/{fn}'
            and job['sha256'] == digests[fn], 'frozen model identity')
    with np.load(io.BytesIO(verified(run / 'val_index.npz', digests['val_index.npz'])),
                 allow_pickle=False) as idx:
        require(np.array_equal(idx['ids'], common['low_ids']) and idx['labels'].tolist() == CLASSES
                and np.array_equal(idx['truth'], common['low_truth']), 'reference alignment')
    refname = f'validation/epoch_{epoch:02d}.npz'
    with np.load(io.BytesIO(verified(run / refname, digests[refname])), allow_pickle=False) as ref:
        low = ref['logits']
        require(int(ref['epoch']) == epoch and low.shape == (2102, 8)
                and np.isfinite(low).all(), 'reference shape')
    load_selected(net, verified(run / fn, job['sha256']), cfg, epoch)
    with torch.inference_mode():
        logits = torch.cat([net(part) for part in x.split(BATCH)]).numpy()
    require(logits.shape == (1600, 8) and logits.dtype == np.float32 and np.isfinite(logits).all(),
            'CPU inference')
    pred = decode_predictions(logits, mode='raw').astype(np.uint8)
    low_pred = decode_predictions(low, mode='raw').astype(np.uint8)
    require(np.array_equal(pred, logits >= 0) and np.array_equal(low_pred, low >= 0), 'boundary')
    return dict(arm=group, seed=seed, epoch=epoch, weight_sha256=job['sha256'],
                logits=logits, pred=pred, low_logits=low, low_pred=low_pred,
                low_archive_sha256=digests[refname])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--drive', type=Path, default=Path('G:/我的云端硬盘/Wafer_Completion_v3'))
    args = parser.parse_args()
    plan = read_plan(SELECTED)
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    common, wafers = inputs(plan)
    run = DEST / '高阶开发评价' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run.mkdir(parents=True, exist_ok=False)
    print('OUT', run, flush=True)
    info = dict(started=now(), version=VERSION, selection_sha256=SELECTION_SHA,
                raw_sha256=RAW_SHA, split_sha256=SPLIT_SHA, script_sha256=file_sha(Path(__file__)),
                replay_code_sha256=file_sha(REPLAY / 'verify_selected.py'),
                split='standard.val', high_dev_unique={'3':1200, '4':400},
                dedup='first matrix occurrence within standard.val orders 3 and 4, same target',
                low='2102 original standard.val records, archived selected logits', test_used=False,
                labels=CLASSES, threshold=0.5, mode='raw', device='cpu', dtype='float32',
                python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__),
                threads=torch.get_num_threads(), batch=BATCH, memory_format='channels_last',
                metrics=['exact match', 'mean per-image Jaccard', 'FN and FP labels per 100 images'])
    dump(run / 'protocol.json', info)
    np.savez_compressed(run / 'index.npz', **common)
    net = build_model('resnet18').to(memory_format=torch.channels_last).eval()
    x = torch.from_numpy(np.stack([encode(a) for a in wafers])).contiguous(memory_format=torch.channels_last)
    failures = []
    for i, job in enumerate(plan['jobs'], 1):
        started = time.perf_counter()
        try:
            values = evaluate(args.drive, plan, job, net, x, common)
            np.savez_compressed(run / f"{job['arm']}_{job['seed']}.npz", **values)
            print(f"{i:2}/18 {job['job']:16} epoch {job['epoch']:2}  {time.perf_counter()-started:.1f}s", flush=True)
        except Exception as exc:
            failures.append((job['job'], repr(exc)))
            print('ERROR', failures[-1], flush=True)
    if failures:
        dump(run / 'incomplete.json', failures)
        raise RuntimeError(failures)
    dump(run / 'complete.json', dict(finished=now(), n=18, sha256={
        p.name: file_sha(p) for p in sorted(run.iterdir()) if p.is_file()}))
    print('DEV INFERENCE COMPLETE 18/18', flush=True)


if __name__ == '__main__':
    main()
