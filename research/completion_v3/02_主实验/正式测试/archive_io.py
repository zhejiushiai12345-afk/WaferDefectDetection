"""Single-batch, resumable output. A receipt binds each array to the protocol and row order."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import re
from uuid import uuid4

import numpy as np

from protocol import (PRE, FINAL, PLAN, LABELS, PLAN_SHA, CSV_SHA, AP, ALT, AP_SHA, EM_SHA, HERE,
                      arrays, check, check_gpu, configuration,
                      decode, dump, file_sha, load_plan, now, npz, publish, read_verified, sha)
from samples import index_from_archive
from statistics_eval import analyze
from report import report


LEGACY_DEV='20261216T115941Z_9f7d322f'
LEGACY_RECEIPT='5a68c6afeb5ff4c6b2ff224973d4a9e7a87730024e2760052862806b7b4c6faf'
LEGACY_PLAN='03ed9b79a4745907605b668682e21ffd6a06815c9d89827a88a11882a5c9cd57'


def batch_path(development,name):
    base = PRE if development else FINAL
    check(re.fullmatch(r'\d{8}T\d{6}Z_[0-9a-f]{8}',name) is not None, '批次名格式不符')
    path = base/name
    check(path.resolve()==path,'批次路径不能重定向')
    return path


def new_run(development):
    name = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_')+uuid4().hex[:8]
    path = batch_path(development,name)
    path.mkdir(parents=True,exist_ok=False)
    (path/'predictions').mkdir()
    print('OUT',path,flush=True)
    return path


@contextmanager
def record_errors(run):
    try:
        yield
    except BaseException as exc:
        dump(run/('error_'+uuid4().hex+'.json'),dict(time=now(),reason=repr(exc)))
        raise


def same_or_new(path,blob):
    if path.exists():
        read_verified(path,sha(blob))
    else:
        publish(path,blob)


def initialize(run,development,details):
    check(not (run/'complete.json').exists(),'已完成批次不能重新执行')
    if not development:
        check_gpu(details['engine'])
    prov = dict(split='standard.val' if development else 'standard.test',
                test_used=not development,config=configuration(),details=details)
    path = run/'protocol.json'
    if path.exists():
        old=json.loads(path.read_bytes())
        old.pop('started')
        check(prov==old,'协议、代码或执行环境变化，禁止跨版本续跑')
    else:
        dump(path,dict(started=now(),**prov))
    same_or_new(run/'36项入选清单.csv',read_verified(PLAN/'36项入选清单.csv',CSV_SHA))
    same_or_new(run/'正式测试实施方案.md',read_verified(PLAN/'正式测试实施方案.md',PLAN_SHA))
    same_or_new(run/'AP6_selection.json',read_verified(AP/'selection.json',AP_SHA))
    same_or_new(run/'EMR_selection.json',read_verified(ALT/'selection.json',EM_SHA))
    # Non-executable snapshots for recovery, only load code from the project's program directory.
    (run/'code').mkdir(exist_ok=True)
    for name,digest in prov['config']['code'].items():
        same_or_new(run/'code'/(name+'.txt'),read_verified(HERE/name,digest))


def save_index(run,idx):
    path = run/'index.npz'
    if path.exists():
        original = index_from_archive(arrays(path.read_bytes()),idx.development)
        check(all(np.array_equal(original.packed()[k],v) for k,v in idx.packed().items()),'续跑索引变化')
    else:
        publish(path,npz(idx.packed()))
    same_or_new(run/'样本映射.csv',idx.table())


def identity(run,j):
    return dict(item_id=j.name,epoch=j.epoch,weight_sha256=j.sha256,
                protocol_sha256=file_sha(run/'protocol.json'),index_sha256=file_sha(run/'index.npz'))


def pack(idx,j,logits):
    scores,pred = decode(logits)
    idx.validate_pred(pred)
    y = idx.truth
    inter,union = (y&pred).sum(1),(y|pred).sum(1)
    high = ~idx.low
    return dict(ids=idx.ids,labels=np.array(LABELS),item_id=j.name,epoch=j.epoch,
                weight_sha256=j.sha256,logits=logits,scores=scores,pred=pred,
                correct=np.all(pred==y,axis=1),fn=y&~pred,fp=pred&~y,
                high_rows=np.flatnonzero(high),high_jaccard=inter[high]/union[high])


def load_item(run,idx,j):
    folder=run/'predictions'
    receipt=json.loads((folder/(j.name+'.json')).read_bytes())
    check(receipt['identity']==identity(run,j),'归档身份不符 '+j.name)
    stored=arrays(read_verified(folder/(j.name+'.npz'),receipt['sha256']))
    expected=pack(idx,j,stored['logits'])
    check(expected.keys()==stored.keys() and all(np.array_equal(stored[k],v) for k,v in expected.items()),
          '归档行序或判定不符 '+j.name)
    return stored['logits']


def put_item(run,idx,j,compute):
    folder=run/'predictions'
    receipt=folder/(j.name+'.json')
    path=folder/(j.name+'.npz')
    if receipt.exists():
        load_item(run,idx,j)
        return 'verified'
    # Interrupted between publishing data and its receipt: preserve the orphan, rerun that job.
    if path.exists():
        path.rename(path.with_suffix('.'+uuid4().hex+'.uncommitted'))
    start=now()
    blob=npz(pack(idx,j,compute()))
    publish(path,blob)
    dump(receipt,dict(identity=identity(run,j),sha256=sha(blob),started=start,finished=now()))
    return 'ok'


def recompute(run,development,*,legacy=False):
    config=configuration()
    if legacy:
        # Only verify.py can request a read-only replay of this specific historical batch.
        # Do not execute its archived code or admit it as a v1.1 preflight.
        check(development and run==batch_path(True,LEGACY_DEV),'历史复核仅限指定的开发批次')
        receipt=json.loads(read_verified(run/'complete.json',LEGACY_RECEIPT))
        protocol=json.loads(read_verified(run/'protocol.json',receipt['files']['protocol.json']))
        config.update(plan_sha256=LEGACY_PLAN,code=protocol['config']['code'])
    else:
        protocol=json.loads((run/'protocol.json').read_bytes())
    jobs,_=load_plan(run,plan_digest=config['plan_sha256'])
    if not development:
        check_gpu(protocol['details']['engine'])
    check(protocol['test_used']==(not development) and protocol['split']==(
        'standard.val' if development else 'standard.test') and protocol['config']==config,
          '分区、分析版本或环境不符')
    for name,digest in protocol['config']['code'].items():
        read_verified(run/'code'/(name+'.txt'),digest)
    idx=index_from_archive(arrays((run/'index.npz').read_bytes()),development)
    read_verified(run/'样本映射.csv',sha(idx.table()))
    logits={j.key:load_item(run,idx,j) for j in jobs}
    files,stats=analyze(idx,jobs,logits)
    files['开发预检结果.md' if development else '正式测试结果.md']=report(idx,stats)
    return files,stats


def inventory(run):
    return {p.relative_to(run).as_posix():file_sha(p) for p in sorted(run.rglob('*'))
            if p.is_file() and p!=run/'complete.json'}


def finish(run,development,files,checks):
    for name,blob in files.items():
        same_or_new(run/name,blob)
        read_verified(run/name,sha(blob))
    dump(run/'complete.json',dict(finished=now(),test_used=not development,
         jobs=36,original=3802,main=3702,checks=checks,files=inventory(run)))


def verify_batch(run,development,*,legacy=False):
    done=json.loads((run/'complete.json').read_bytes())
    check(done['test_used']==(not development) and done['jobs']==36 and
          done['files']==inventory(run),'批次不完整或摘要变化')
    files,_=recompute(run,development,legacy=legacy)
    for name,blob in files.items():
        read_verified(run/name,sha(blob))
    return done
