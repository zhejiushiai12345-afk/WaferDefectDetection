"""Run the frozen low-EMR choices on the same dev maps and CPU as the AP6 comparison."""
import argparse
import io
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

from select_emr import (HERE, OUT, AP_SHA, DRIVE, THRESHOLDS, check, read_verified,
                        digest, write_json, utc, ap)
sys.path.insert(0, str(HERE.parent/'高阶开发评价'))
import infer_dev as dev
from src.evaluate import decode_predictions

BASE = dev.DEST / '高阶开发评价' / '20261216T093252Z'
BASE_HASH = '3709f782db3cb7a4c9d52b6f7d9de2efcb79a9b3e300f8fabf4b27a1cf4e6771'


def frozen(run, sha):
    lock = json.loads(read_verified(run/'selection.json',sha))
    orig = dev.read_plan(dev.SELECTED)
    check(lock['release']==orig['release'] and lock['ap_selection_sha256']==AP_SHA
          and lock['threshold']==0.5 and lock['labels']==dev.CLASSES
          and not lock['test_used'] and not lock['high_dev_used_for_selection']
          and lock['count']==2102 and lock['selection']=='low_EMR'
          and lock['sensitivity_only_on_fixed_checkpoints']==THRESHOLDS
          and lock['curve_sha256']==dev.file_sha(run/'低阶逐轮.csv')
          and [j['job'] for j in lock['jobs']]==ap.JOBS, 'selection lock')
    for j, old in zip(lock['jobs'],orig['jobs']):
        key = f"seed{j['seed']}/{j['arm']}"
        check(j['job']==old['job']==key and j['ap_epoch']==old['epoch']
              and j['complete_sha256']==old['complete_sha256'] and j['low_exact']>=j['ap_low_exact']
              and j['epoch']==min(j['tied_epochs']) and 1<=j['epoch']<=30
              and j['weight']==f"runs/{dev.VERSION}/{key}/epochs/epoch_{j['epoch']:02d}.pth",key)
    return lock, orig


def baseline():
    info = json.loads(read_verified(BASE/'complete.json',BASE_HASH))
    check(info['n']==18 and len(info['sha256'])==20,'baseline files')
    for f,h in info['sha256'].items():
        check(dev.file_sha(BASE/f)==h, f)
    proto = json.loads((BASE/'protocol.json').read_bytes())
    check(proto['selection_sha256']==AP_SHA and proto['threshold']==.5 and
          proto['script_sha256']==dev.file_sha(Path(dev.__file__)) and
          proto['replay_code_sha256']==dev.file_sha(dev.REPLAY/'verify_selected.py')
          and proto['device']=='cpu' and proto['batch']==dev.BATCH and proto['mode']=='raw'
          and proto['labels']==dev.CLASSES and not proto['test_used'], 'baseline protocol')
    return proto


def forward(base, job, lock, net, x, common):
    epoch = job['epoch']
    key = job['job']
    folder = base / 'runs' / dev.VERSION / key
    doc = json.loads(read_verified(folder/'complete.json',job['complete_sha256']))
    cfg, files = doc['identity'],doc['files']
    low_file = f'validation/epoch_{epoch:02d}.npz'
    weight = f'epochs/epoch_{epoch:02d}.pth'
    check(cfg['release']==lock['release'] and cfg['seed']==job['seed'] and cfg['arm']==job['arm']
          and cfg['classes']==dev.CLASSES and cfg['model']=='resnet18'
          and not cfg['test_used'] and not cfg['high_dev_used']
          and doc['best']['epoch']==job['ap_epoch'] and files[weight]==job['sha256']
          and files[low_file]==job['low_archive_sha256'], key)
    with np.load(io.BytesIO(read_verified(folder/'val_index.npz',files['val_index.npz'])),
                 allow_pickle=False) as idx:
        check(np.array_equal(idx['ids'],common['low_ids']) and idx['labels'].tolist()==dev.CLASSES
              and np.array_equal(idx['truth'],common['low_truth']), 'low validation alignment')
    with np.load(io.BytesIO(read_verified(folder/low_file,files[low_file])),allow_pickle=False) as f:
        low = f['logits']
        check(int(f['epoch'])==epoch and low.shape==(2102,8) and np.isfinite(low).all(), low_file)
    lp = decode_predictions(low,mode='raw').astype(np.uint8)
    check(np.all(lp==common['low_truth'],axis=1).sum()==job['low_exact'], 'low score')
    dev.load_selected(net,read_verified(folder/weight,job['sha256']),cfg,epoch)
    with torch.inference_mode():
        z = torch.cat([net(part) for part in x.split(dev.BATCH)]).numpy()
    check(z.shape==(1600,8) and z.dtype==np.float32 and np.isfinite(z).all(), 'logits')
    pred = decode_predictions(z,mode='raw').astype(np.uint8)
    check(np.array_equal(pred,z>=0), 'threshold rounding')
    return dict(arm=job['arm'], seed=job['seed'], epoch=epoch, weight_sha256=job['sha256'],
                logits=z, pred=pred, low_logits=low, low_pred=lp, low_archive_sha256=files[low_file])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run')
    p.add_argument('selection_sha256')
    p.add_argument('--drive',type=Path,default=DRIVE)
    args = p.parse_args()
    run = OUT / args.run
    lock,orig = frozen(run,args.selection_sha256)
    proto = baseline()
    torch.set_num_threads(proto['threads'])
    check(proto['torch']==str(torch.__version__) and proto['numpy']==np.__version__
          and proto['python']==platform.python_version(), 'software environment mismatch')
    common,wafers = dev.inputs(orig)
    with np.load(BASE/'index.npz',allow_pickle=False) as idx:
        check(all(np.array_equal(idx[k],v) for k,v in common.items()), 'high/low order or IDs')
    out = run/'predictions'
    out.mkdir(exist_ok=False)
    write_json(run/'protocol.json',dict(started=utc(),selection_sha256=args.selection_sha256,
               index_and_ap6_predictions=BASE.name,ap6_complete_sha256=BASE_HASH,
               script_sha256=dev.file_sha(Path(__file__)),device='cpu',threads=proto['threads'],
               batch=dev.BATCH,torch=str(torch.__version__),numpy=np.__version__,
               split='standard.val',high_unique=[1200,400],low_original=2102,mode='raw',
               threshold=.5,checkpoint_selection='low_EMR',test_used=False))
    net = dev.build_model('resnet18').to(memory_format=torch.channels_last).eval()
    x = torch.from_numpy(np.stack([dev.encode(a) for a in wafers])).contiguous(memory_format=torch.channels_last)
    hashes = {}
    for i, job in enumerate(lock['jobs'],1):
        t = time.perf_counter()
        data = forward(args.drive,job,lock,net,x,common)
        name = f"{job['arm']}_{job['seed']}.npz"
        np.savez_compressed(out/name,**data)
        hashes[name] = dev.file_sha(out/name)
        print(f"{i:02d}/18 {job['job']:16} epoch {job['epoch']:2}  {time.perf_counter()-t:.1f}s",flush=True)
    write_json(run/'complete.json',dict(finished=utc(),predictions=hashes,
               protocol_sha256=dev.file_sha(run/'protocol.json'),selection_sha256=args.selection_sha256))
    print('EMR DEV INFERENCE COMPLETE 18/18', flush=True)


if __name__=='__main__':
    main()
