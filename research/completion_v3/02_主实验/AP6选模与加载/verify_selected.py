"""Verify the 18 frozen AP6 choices with fresh, low-order-only inference.

The training directories are input-only. A new directory holds each run. Numeric
differences are reported, never used to change a selected epoch.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import platform
import sys
import time
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torchvision

SELECTION_SHA = '997a1aa8b46e5a07dcc597d3e3dd98643dfea9819c79c79ee21483fb1a72c6cf'
ARCHIVE_SHA = 'fce8d41a8f4d2f8b53cc32d40ae35ec801a932aefc4e1c72015c26b715e943e9'
VERSION = 'e8bf285e4192e269'
ARMS = ['L0', 'M', 'C0', 'O', 'C3-20', 'C1', 'C2', 'C3-10', 'C3-30']
CLASSES = ['C', 'D', 'EL', 'ER', 'L', 'NF', 'S', 'R']
ATOL, RTOL = 1e-4, 1e-5


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verified(path, digest):
    for attempt in range(3):
        try:
            data = path.read_bytes()
            require(sha(data) == digest, f'SHA-256 mismatch for {path.name}')
            return data
        except OSError:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def read_plan(path):
    plan = json.loads(verified(path, SELECTION_SHA))
    expect = {f'seed{s}/{g}' for g in ARMS for s in [42, 43]}
    require(plan['release'][:16] == VERSION and plan['archive_sha256'] == ARCHIVE_SHA and
            plan['criterion'] == 'low_AP6' and not plan['test_used'] and not plan['high_dev_used']
            and len(plan['jobs']) == 18 and {m['job'] for m in plan['jobs']} == expect, 'Plan')
    return plan


def prepare(archive, work, plan):
    with zipfile.ZipFile(io.BytesIO(verified(archive, ARCHIVE_SHA))) as z:
        release = z.read('release.json')
        require(sha(release) == plan['release'], 'Release')
        members = json.loads(release)['files']
        (work / 'src').mkdir()
        for name, digest in members.items():
            if name.startswith('src/') and name.endswith('.py'):
                require(Path(name).parent == Path('src'), 'Unexpected source file')
                raw = z.read(name)
                require(sha(raw) == digest, 'Source hash')
                (work / name).write_bytes(raw)
        frozen = z.read('inputs/low.npz')
        require(sha(frozen) == members['inputs/low.npz'], 'Low-order data')
    with np.load(io.BytesIO(frozen), allow_pickle=False) as data:
        ids, y, wafers = data['val_ids'], data['vy'], data['vw']
        require(len(set(ids)) == len(ids) == 2102 and y.shape == (2102, 8)
                and wafers.shape == (2102, 52, 52) and set(data['ids']).isdisjoint(ids)
                and np.isin(y, [0, 1]).all() and y.sum(axis=1).max() <= 2, 'Low-order IDs')
    sys.path.insert(0, str(work))
    from src import LABEL_ORDER
    from src.dataset import encode
    from src.model import build_model
    from src.evaluate import compute_macro_ap
    import src
    require(Path(src.__file__).resolve().parent == (work / 'src').resolve(), 'Wrong module')
    require(list(LABEL_ORDER) == CLASSES, 'Labels')
    x = torch.from_numpy(np.stack([encode(a) for a in wafers]))
    target = y.copy()
    target[:, [5, 7]] = 0

    def ap6(scores):
        value, n = compute_macro_ap(target, scores)
        require(n == 6 and np.isfinite(value), 'AP6 classes')
        return float(value)

    return ids, y, x, build_model('resnet18'), ap6


def load_selected(net, blob, cfg, epoch):
    checkpoint = torch.load(io.BytesIO(blob), map_location='cpu', weights_only=True)
    require(checkpoint['identity'] == cfg and checkpoint['epoch'] == epoch
            and checkpoint['step'] == epoch * 132, 'Model identity or step')
    state = checkpoint['state_dict']
    schema = net.state_dict()
    require(state.keys() == schema.keys(), 'State keys')
    for key, tensor in state.items():
        require(tensor.dtype == schema[key].dtype and tensor.shape == schema[key].shape
                and torch.isfinite(tensor).all().item(), 'Invalid tensor ' + key)
    net.load_state_dict(state, strict=True)
    net.eval()


def forward(net, x):
    with torch.inference_mode():
        z = torch.cat([net(part) for part in x.split(256)]).cpu().numpy()
    require(z.shape == (len(x), 8) and np.isfinite(z).all(), 'Logit shape or values')
    return z


def check_one(base, job, plan, ids, truth, x, net, ap6):
    seed, arm, e = job['seed'], job['arm'], job['epoch']
    key = f'seed{seed}/{arm}'
    require(job['job'] == key and 1 <= e <= 30, 'Job identity')
    folder = base / 'runs' / VERSION / key
    doc = json.loads(verified(folder / 'complete.json', job['complete_sha256']))
    cfg, h, rows = doc['identity'], doc['files'], doc['rows']
    require(cfg['release'] == plan['release'] and cfg['seed'] == seed and cfg['arm'] == arm
            and cfg['model'] == 'resnet18' and cfg['classes'] == CLASSES and
            cfg['epochs'] == len(rows) == 30 and cfg['selection'] == 'low_AP6' and
            cfg['test_used'] is False and cfg['high_dev_used'] is False and
            cfg['tie'] == plan['epsilon'] == 1e-8, 'Training protocol')
    scores = np.array([r['ap6'] for r in rows], dtype=np.float64)
    require(np.isfinite(scores).all() and [r['epoch'] for r in rows] == list(range(1, 31)),
            'Incomplete AP6 curve')
    chosen_epoch = int(np.flatnonzero(scores.max() - scores <= 1e-8)[0]) + 1
    require(chosen_epoch == e and doc['best'] == rows[e - 1]
            and job['ap6'] == scores[e - 1], 'Selected epoch')
    modelname = f'epochs/epoch_{e:02d}.pth'
    require(h[modelname] == job['sha256'] and job['weight'] == f'runs/{VERSION}/{key}/{modelname}',
            'Checkpoint pointer')
    chosen = json.loads(verified(folder / 'chosen.json', h['chosen.json']))
    require(chosen == dict(ap6=job['ap6'], epoch=e, path=modelname,
                           sha256=h[modelname], test_used=False), 'Chosen file')
    idx = 'val_index.npz'
    with np.load(io.BytesIO(verified(folder / idx, h[idx])), allow_pickle=False) as v:
        require(v['labels'].tolist() == CLASSES and np.array_equal(ids, v['ids']) and
                np.array_equal(truth, v['truth']), 'Validation identity')
    name = f'validation/epoch_{e:02d}.npz'
    with np.load(io.BytesIO(verified(folder / name, h[name])), allow_pickle=False) as pred:
        ref = pred['logits']
        require(int(pred['epoch']) == e and ref.shape == (2102, 8) and
                np.isfinite(ref).all(), 'Archived predictions')
    require(abs(ap6(ref) - job['ap6']) < 1e-10, 'Archived AP6')
    load_selected(net, verified(folder / modelname, h[modelname]), cfg, e)
    z = forward(net, x)
    score = ap6(z)
    diff = np.abs(z.astype(np.float64) - ref.astype(np.float64))
    changed = np.any((z >= 0) != (ref >= 0), axis=1)
    close = bool(np.allclose(z, ref, atol=ATOL, rtol=RTOL))
    exact = bool(z.dtype == ref.dtype and z.tobytes() == ref.tobytes())
    tag = 'exact' if exact else ('close' if close and not changed.any() and
                                 abs(score - job['ap6']) <= 1e-8 else 'review')
    row = dict(arm=arm, seed=seed, epoch=e, status=tag, weight_sha256=h[modelname],
               original_ap6=job['ap6'], replay_ap6=score, delta_ap6=score-job['ap6'],
               max_abs_logit=float(diff.max()), mean_abs_logit=float(diff.mean()),
               exact_logits=exact, close_logits=close, changed_at_half=int(changed.sum()),
               n_ids=len(ids), n_logits=int(z.size), train_gpu=job['train_gpu'])
    return row, z, ids[changed].tolist()


def write_new(path, data):
    require(not path.exists(), f'Output already exists: {path}')
    tmp = path.with_name(path.name + '.partial')
    with tmp.open('xb') as f:
        f.write(data)
    require(sha(tmp.read_bytes()) == sha(data), 'Output write failed')
    tmp.rename(path)
    return sha(data)


def serial(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'auto', 'cuda'], default='auto')
    parser.add_argument('--archive', type=Path)
    args = parser.parse_args()
    plan = read_plan(args.plan)
    started = datetime.now(timezone.utc)
    run_id = started.strftime('%Y%m%dT%H%M%SZ_') + uuid.uuid4().hex[:8]
    out = args.out / run_id
    require(not out.resolve().is_relative_to((args.base / 'runs').resolve()), 'Protected runs')
    archive = args.archive or (args.base / plan['archive'])
    dev = args.device if args.device != 'auto' else ('cuda' if torch.cuda.is_available() else 'cpu')
    if dev == 'cpu':
        torch.set_num_threads(min(6, torch.get_num_threads()))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(0)
    device_name = torch.cuda.get_device_name() if dev == 'cuda' else 'CPU'
    print('Low-order AP6 verification', device_name, run_id, flush=True)
    with TemporaryDirectory(prefix='ap6_val_') as td:
        work = Path(td)
        os.environ.update(WAFER_DRIVE_DIR=str(args.base), WAFER_CACHE_DIR=str(work))
        ids, truth, x, net, ap6 = prepare(archive, work, plan)
        x, net = x.to(dev), net.to(dev)
        out.mkdir(parents=True, exist_ok=False)
        meta = dict(run_id=run_id, selection_sha256=SELECTION_SHA, release=plan['release'],
                    replay_script_sha256=sha(Path(__file__).read_bytes()),
                    started_utc=started.isoformat(), gpu_or_cpu=device_name,
                    torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                    python=platform.python_version(), numpy=np.__version__, batch=256,
                    split=plan['validation_split'], test_used=False, high_dev_used=False,
                    selection_changed=False, atol=ATOL, rtol=RTOL,
                    diagnostic='changed_at_half counts wafers with any logit sign change')
        write_new(out / 'started.json', serial(meta))
        rows, checksums, flips, errors = [], {}, {}, {}
        for i, job in enumerate(plan['jobs'], 1):
            key = job['job']
            try:
                row, logits, changed = check_one(args.base, job, plan, ids, truth, x, net, ap6)
                name = key.replace('/', '_') + '.npz'
                b = io.BytesIO()
                np.savez_compressed(b, ids=ids, logits=logits, epoch=job['epoch'],
                                    sha256=job['sha256'], labels=CLASSES)
                checksums[name] = write_new(out / name, b.getvalue())
                rows.append(row)
                flips[key] = changed
                print(f"{i:02d}/18 {key} epoch {job['epoch']} {row['status']} "
                      f"AP6={row['replay_ap6']:.9f} max_diff={row['max_abs_logit']:.3g}", flush=True)
            except Exception as exc:
                errors[key] = f'{type(exc).__name__}: {exc}'
                print('CHECK FAILED', key, errors[key], flush=True)
        if rows:
            csv_file = io.StringIO(newline='')
            writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            checksums['replay.csv'] = write_new(out / 'replay.csv', csv_file.getvalue().encode('utf-8-sig'))
        counts = {t: sum(r['status'] == t for r in rows) for t in ['exact', 'close', 'review']}
        summary = dict(**meta, finished_utc=datetime.now(timezone.utc).isoformat(), verified=len(rows),
                       counts=counts, errors=errors, rows=rows, changed_ids_at_half=flips, files=checksums)
        write_new(out / ('incomplete.json' if errors else 'summary.json'), serial(summary))
        print('Output:', out, flush=True)
        require(not errors and len(rows) == 18, 'Some jobs failed. Check incomplete.json.')
        print('REPLAY FINISHED 18/18', counts, flush=True)


if __name__ == '__main__':
    main()
