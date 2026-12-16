"""Offline checks with random model weights and frozen low-order inputs only."""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch

import select_models as sm
import verify_selected as vs


def expect_error(fn, name):
    try:
        fn()
    except (ValueError, RuntimeError):
        return
    raise AssertionError(name)


def main():
    torch.set_num_threads(4)
    torch.manual_seed(4242)
    plan = vs.read_plan(sm.TARGET / 'selection.json')
    vs.require(sm.choose([0.75, 0.75 + 5e-9] + [0.3] * 28) == 1, 'tie rule')
    vs.require(sm.choose([0.75, 0.75 + 2e-8] + [0.3] * 28) == 2, 'peak rule')
    expect_error(lambda: sm.choose([0.5] * 29), 'short curve')
    expect_error(lambda: sm.choose([float('nan')] * 30), 'invalid curve')
    archive = sm.HERE.parent / 'Colab并行训练' / '交付' / plan['archive']
    with TemporaryDirectory(prefix='test_ap6_', dir=sm.HERE) as td:
        temp = Path(td)
        app = temp / 'app'
        app.mkdir()
        ids, y, x, net, ap6 = vs.prepare(archive, app, plan)
        vs.require(x.shape == (2102, 3, 52, 52), 'input')
        job = plan['jobs'][0].copy()
        e, key = job['epoch'], job['job']
        cfg = dict(release=plan['release'], seed=job['seed'], arm=job['arm'], model='resnet18',
                   classes=vs.CLASSES, epochs=30, selection='low_AP6', test_used=False,
                   high_dev_used=False, tie=1e-8)
        buf = io.BytesIO()
        torch.save(dict(identity=cfg, epoch=e, step=e*132, state_dict=net.state_dict()), buf)
        blob = buf.getvalue()
        expect_error(lambda: vs.load_selected(net, blob, cfg, e+1), 'wrong epoch accepted')
        vs.load_selected(net, blob, cfg, e)
        ref = vs.forward(net, x)
        a = ap6(ref)
        job.update(sha256=vs.sha(blob), ap6=a)
        path = temp / 'runs' / vs.VERSION / key
        h = {}
        def put(name, data):
            (path / name).parent.mkdir(parents=True, exist_ok=True)
            h[name] = vs.write_new(path / name, data)
        def as_npz(**kw):
            b = io.BytesIO()
            np.savez_compressed(b, **kw)
            return b.getvalue()
        name = f'epochs/epoch_{e:02d}.pth'
        put(name, blob)
        put('chosen.json', vs.serial(dict(epoch=e, ap6=a, path=name, sha256=job['sha256'], test_used=False)))
        put('val_index.npz', as_npz(labels=vs.CLASSES, ids=ids, truth=y))
        put(f'validation/epoch_{e:02d}.npz', as_npz(epoch=e, logits=ref))
        rows = [dict(epoch=i, ap6=a if i==e else 0.0) for i in range(1,31)]
        doc = dict(identity=cfg, files=h, rows=rows, best=rows[e-1])
        job['complete_sha256'] = vs.write_new(path / 'complete.json', vs.serial(doc))
        def run():
            return vs.check_one(temp, job, plan, ids, y, x, net, ap6)
        row, scores, changed = run()
        vs.require(row['status']=='exact' and not changed and np.array_equal(scores,ref), 'replay')
        (path / name).write_bytes(blob[:100])
        expect_error(run, 'truncated data')
        print('OK: random weights only, CPU, low validation. Tie, strict load, replay and corruption checks.')


if __name__ == '__main__':
    main()
