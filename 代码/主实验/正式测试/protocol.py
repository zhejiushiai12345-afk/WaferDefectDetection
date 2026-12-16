"""Shared, read-only input contract. No corpus or split is loaded at import."""
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform
from uuid import uuid4

import numpy as np
import scipy
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PLAN = ROOT / '01_研究主线/正式测试实施方案_20261216'
STAGE = ROOT / '01_研究主线/阶段小结与证据_20261216'
TRAIN = HERE.parent / 'Colab并行训练'
REPLAY = HERE.parent / 'AP6选模与加载'
REPO = ROOT / '03_代码与复现/WaferDefectDetection'
VERSION = 'e8bf285e4192e269'
DEST = ROOT / '04_数据与模型/Completion_v3' / VERSION
AP = DEST / 'AP6'
DEV = AP / '高阶开发评价/20261216T093252Z'
ALT = DEST / '低阶EMR选模对照/20261216T095237Z'
PRE = DEST / '开发预检'
FINAL = DEST / '正式测试'
LABELS = ['C','D','EL','ER','L','NF','S','R']
ARMS = ['L0','M','C0','O','C1','C2','C3-10','C3-20','C3-30']
SEEDS = (42, 43)
RULES = ('AP6', 'EMR')
LEVELS = ('低阶','三阶','四阶')
AP_SHA = '997a1aa8b46e5a07dcc597d3e3dd98643dfea9819c79c79ee21483fb1a72c6cf'
EM_SHA = '4e4ac9e4241ebf5dae29fe5433efe2a9901dd8f4d478b1f861dedd30e7734408'
PLAN_SHA = 'eadbf07bcf8a00181888ec529f1a5b2cde6256d3aed9fc3f187c74d7413d952e'
CSV_SHA = '6eeaccbcac5062192793e78488c075118dcb9cf3989bfb6b091b8f1b5070f5eb'
RAW_SHA = '03c886504193eb532180811a2c5d57b169614623ad1bb11da51b30fe8b5df5c9'
SPLIT_SHA = 'd817d9e495a20a22a9cf327fd9ab6063f66739bbed6a1f0c2319531208b8bfd3'
STAGE_SHA = '5084c24e6379fe8c6bfd0fa6a4052b2980e6144fcfa0867748d91a19b82f6a6d'
REPLAY_SHA = '599cedb9dcdd8600d3fce802083c059e1c6f24adfefcf4a7ccd0482949bc68f9'
LOW_SHA = 'ac2c8be1b53608baa5ce40a33ed138887ad8c9b490bb8a7f300e084b3a6889c9'
TRIALS = 10_000
RNG_SEED = 20261216


def check(condition, message):
    # Validation must survive python -O.
    if not condition:
        raise ValueError(message)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def read_verified(path, digest):
    content = path.read_bytes()
    check(sha(content) == digest, f'SHA-256 不一致 {path}')
    return content


def file_sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def publish(path, data):
    """A failed write never counts as a finished item. Do not replace any previous output."""
    check(not path.exists(), f'禁止覆盖 {path}')
    tmp = path.with_name(path.name + '.' + uuid4().hex + '.part')
    with tmp.open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    # Native Windows rename refuses existing targets.
    tmp.rename(path)


def dump(path, obj):
    publish(path, (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True,
                              allow_nan=False)+'\n').encode())


def npz(data):
    buf = io.BytesIO()
    np.savez_compressed(buf, **data)
    return buf.getvalue()


def arrays(blob):
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def csv_bytes(headers, rows):
    data = io.StringIO(newline='')
    writer = csv.writer(data)
    writer.writerow(headers)
    writer.writerows(rows)
    return data.getvalue().encode('utf-8-sig')


def csv_input(blob):
    return csv.DictReader(io.StringIO(blob.decode('utf-8-sig'), newline=''))


@dataclass(frozen=True)
class Job:
    rule: str
    arm: str
    seed: int
    epoch: int
    weight: str
    sha256: str
    complete_sha256: str

    @property
    def key(self):
        return self.rule, self.arm, self.seed

    @property
    def name(self):
        return f'{self.rule}_{self.arm}_{self.seed}'


def load_plan(snapshot=None, *, plan_digest=PLAN_SHA):
    folder = snapshot if snapshot else PLAN
    read_verified(folder/'正式测试实施方案.md', plan_digest)
    ap = json.loads(read_verified(snapshot/'AP6_selection.json' if snapshot else AP/'selection.json', AP_SHA))
    em = json.loads(read_verified(snapshot/'EMR_selection.json' if snapshot else ALT/'selection.json', EM_SHA))
    check(ap['release'] == em['release'] and ap['release'][:16] == VERSION
          and ap['model_labels'] == em['labels'] == LABELS and not ap['test_used']
          and not em['test_used'] and em['ap_selection_sha256'] == AP_SHA
          and not ap['high_dev_used'] and not em['high_dev_used_for_selection'], '选轮协议不符')
    selections = {(r,j['arm'],j['seed']):j for r,d in zip(RULES,(ap,em)) for j in d['jobs']}
    jobs = []
    for row in csv_input(read_verified(folder/'36项入选清单.csv', CSV_SHA)):
        j = Job(row['selector'],row['arm'],int(row['seed']),int(row['epoch']),row['weight'],
                row['sha256'],row['complete_sha256'])
        ref = selections[j.key]
        check(row['item_id']==j.name and row['version']==VERSION and row['threshold']=='0.5'
              and row['selection_sha256']==(AP_SHA if j.rule=='AP6' else EM_SHA)
              and j.weight==f'runs/{VERSION}/seed{j.seed}/{j.arm}/epochs/epoch_{j.epoch:02d}.pth'
              and all(getattr(j,k)==ref[k] for k in ('epoch','weight','sha256','complete_sha256'))
              and ref['complete_sha256']==selections['AP6',j.arm,j.seed]['complete_sha256'], j.name)
        jobs.append(j)
    check(len(jobs)==len({j.sha256 for j in jobs})==36
          and {j.key for j in jobs}=={(r,g,s) for r in RULES for g in ARMS for s in SEEDS},
          '36 项覆盖不完整')
    return jobs, ap


def configuration():
    return dict(version=VERSION, plan_sha256=PLAN_SHA, csv_sha256=CSV_SHA, ap6=AP_SHA, emr=EM_SHA,
                labels=LABELS, mode='raw', threshold=0.5, trials=TRIALS, rng_seed=RNG_SEED,
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                code={p.name:file_sha(p) for p in sorted(HERE.glob('*.py'))})


def check_gpu(config):
    """The formal protocol never permits CPU inference, AMP or reduced-precision TF32."""
    expected = dict(device='cuda:0', dtype='float32', batch=64, memory_format='channels_last',
                    model='resnet18', amp=False, cudnn_deterministic=True, cudnn_benchmark=False,
                    matmul_tf32=False, cudnn_tf32=False)
    check(all(config.get(key)==value for key,value in expected.items()) and
          all(config.get(key) for key in ('gpu','cuda','torch','torchvision','cudnn')),
          '正式推理须使用同一 CUDA GPU 和规定的 float32 设置')


def decode(logits):
    check(logits.ndim==2 and logits.shape[1]==8 and logits.dtype==np.float32
          and np.isfinite(logits).all(), '八列 float32 预测必须为有限值')
    # Identical to src.evaluate.sigmoid and raw 0.5, including float32 boundaries.
    scores = expit(logits.astype(np.float64)).astype(np.float32)
    return scores, scores >= np.float32(0.5)


def labels(bits):
    return '+'.join(k for k,on in zip(LABELS,bits) if on) or '无'
