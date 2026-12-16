"""Rehearse the protocol exclusively from pre-existing development archives."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from dev_guard import install
if __name__=='__main__':
    OPENED=install()

import argparse
import io
import json
import numpy as np

from protocol import (AP_SHA, EM_SHA, ALT, DEV, LABELS, LEVELS, LOW_SHA, ROOT, RULES, STAGE,
                      STAGE_SHA, TRAIN, arrays, check, csv_input, decode, dump, labels, load_plan,
                      read_verified, sha)
from samples import Index, wafer_hash
from archive_io import finish, initialize, new_run, put_item, recompute, record_errors, save_index


class Archive:
    def __init__(self):
        self.manifest=json.loads(read_verified(STAGE/'证据校验清单.json',STAGE_SHA))
        check(self.manifest['test_used'] is False,'证据分区')
        self.seen={}
        for folder,digest in ((DEV,AP_SHA),(ALT,EM_SHA)):
            doc=json.loads(self.read(folder/'protocol.json'))
            check(doc['split']=='standard.val' and doc['test_used'] is False
                  and doc['selection_sha256']==digest and doc['mode']=='raw' and doc['threshold']==0.5,
                  '开发预测协议')
        self.base=json.loads(self.read(DEV/'complete.json'))['sha256']
        self.alt=json.loads(self.read(ALT/'complete.json'))['predictions']

    def read(self,p):
        rel=p.relative_to(ROOT).as_posix()
        digest=(self.manifest['output_paths_relative_to_this_folder'][p.name] if p.parent==STAGE
                else self.manifest['source_paths_relative_to_root'][rel])
        data=read_verified(p,digest)
        self.seen[rel]=digest
        return data

    def index(self):
        z=arrays(self.read(DEV/'index.npz'))
        check(z['labels'].tolist()==LABELS and z['duplicate_to_kept'].shape==(100,2),'开发索引')
        with np.load(io.BytesIO(read_verified(TRAIN/'inputs/low.npz',LOW_SHA)),allow_pickle=False) as bank:
            check(np.array_equal(bank['val_ids'],z['low_ids']) and np.array_equal(bank['vy'],z['low_truth']),
                  '低阶验证行序或真值')
            lh=np.array([wafer_hash(w) for w in bank['vw']])
        lookup={s:i for i,s in enumerate(z['ids'])}
        dup=z['duplicate_to_kept']
        check(all(d>k and k in lookup for d,k in dup),'高阶重复映射')
        self.extra=np.array([lookup[k] for k in dup[:,1]])
        ids=np.concatenate([z['low_ids'],z['ids'],dup[:,0]])
        truth=np.concatenate([z['low_truth'],z['truth'],z['truth'][self.extra]])
        hashes=np.concatenate([lh,z['matrix_sha'],z['matrix_sha'][self.extra]])
        idx=Index(ids,truth,hashes,True)
        check(idx.main[:3702].all() and not idx.main[3702:].any() and
              np.array_equal(idx.ids[idx.rep[3702:]],dup[:,1]),'开发映射偏离原口径')
        return idx

    def logits(self,j):
        name=f'{j.arm}_{j.seed}.npz'
        base,digests=(DEV,self.base) if j.rule=='AP6' else (ALT/'predictions',self.alt)
        blob=self.read(base/name)
        check(sha(blob)==digests[name],'预测摘要 '+j.name)
        z=arrays(blob)
        check(all(z[k].item()==getattr(j,k) for k in ('arm','seed','epoch'))
              and z['weight_sha256'].item()==j.sha256, '开发权重身份 '+j.name)
        val=np.concatenate([z['low_logits'],z['logits']])
        check(val.shape==(3702,8) and np.array_equal(decode(val)[1],
              np.concatenate([z['low_pred'],z['pred']])), '0.5 复算不符 '+j.name)
        return np.concatenate([val,z['logits'][self.extra]])


def validate_reference(src,idx,stats):
    """Compare all archived labels, all 108 group/order totals, 576 combination error profiles."""
    expected={sid:i for i,sid in enumerate(idx.ids[:3702])}
    seen=set()
    for row in csv_input(src.read(ALT/'逐图对照.csv')):
        g,s,i=row['组别'],int(row['种子']),expected[row['样本ID']]
        check((g,s,i) not in seen and idx.combo[i]==row['真实标签'] and idx.level[i]==row['阶数'],
              '逐图真值或重复行')
        seen.add((g,s,i))
        for r in RULES:
            key=(r,g,s)
            check(labels(stats['preds'][key][i])==row[r+'预测'] and
                  int(stats['correct'][key][i])==int(row[r+'全对']),'逐图预测不符 '+row['样本ID'])
    check(len(seen)==66636,'逐图行数')
    keys=set()
    for row in csv_input(src.read(ALT/'固定模型阈值对照.csv')):
        if float(row['阈值'])!=.5:
            continue
        key=(False,row['选模'],row['组别'],int(row['种子']),row['阶数'])
        n,ok,emr,jac,fn,fp=stats['overview'][key]
        check(key not in keys and n==int(row['图数']) and ok==int(row['全对图数'])
              and abs(emr-float(row['全对率(%)']))<1e-10,'分阶全对率不符')
        keys.add(key)
        if jac is not None:
            ref=[float(row[c]) for c in ('高阶Jaccard(%)','每百图漏报标签','每百图误报标签')]
            check(np.allclose([jac,fn,fp],ref,rtol=0,atol=1e-10),'辅助指标不符')
    check(len(keys)==108,'分阶行数')
    combos={(u[0],u[1],u[2],u[5]):u for u in stats['combos']}
    check(len(combos)==576,'16 组合覆盖')
    for x in csv_input(src.read(STAGE/'16种组合逐类漏报与误报.csv')):
        item=combos.pop((x['选模'],x['组别'],int(x['种子']),x['组合']))
        ref=[int(x[t]) for t in ['入选轮','图数','全对图数','漏报标签总数','误报标签总数']+
             [prefix+k for prefix in ('漏报','误报') for k in LABELS]]
        check([item[3],*item[6:8],*item[12:]]==ref,'组合计数不符')
    check(not combos,'组合明细缺失')
    for test,expected_counts in zip(stats['tests'],[(244,13),(96,9),(319,1),(294,0)]):
        check(tuple(test[9:11])==expected_counts,'纠正与新增错误数量不符')
    check(len(stats['intervals'])==24 and len(stats['tests'])==4,'统计表行数')
    for t,bounds in zip(stats['intervals'][::12],[(11.75,14.791666666666666),(73.,79.875)]):
        check(t[:3]==['AP6','C3-20','L0'] and np.allclose(t[-2:],bounds,rtol=0,atol=1e-10),
              '主比较开发区间偏离旧逐图复算')
    return dict(archive_jobs=36,matched_paired_rows=len(seen),matched_summaries=len(keys),
                matched_combinations=576,comparisons=len(stats['intervals']),holm_family=4,
                direct_prediction_rows=36*3702,restored_rows=36*100,low_unique=2098,
                low_records=2102,unique_high=1600,raw_high=1700,model_inference=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check-only',action='store_true',help='只在内存中检查，不生成批次')
    args=p.parse_args()
    jobs,_=load_plan()
    src=Archive()
    idx=src.index()
    data={j.key:src.logits(j) for j in jobs}
    if args.check_only:
        from statistics_eval import analyze
        _,stats=analyze(idx,jobs,data)
        print(validate_reference(src,idx,stats))
        return
    run=new_run(True)
    with record_errors(run):
        initialize(run,True,dict(source='archived standard.val only',evidence_sha256=STAGE_SHA,
                   low_sha256=LOW_SHA,high_duplicates='100 restored via duplicate_to_kept',
                   order='low, unique high, restored high',weight_files_read=False))
        save_index(run,idx)
        for j in jobs:
            put_item(run,idx,j,lambda:data[j.key])
        files,stats=recompute(run,True)
        checks=validate_reference(src,idx,stats)
        dump(run/'开发来源.json',dict(verified=src.seen,opened_project_inputs=sorted(OPENED)))
        finish(run,True,files,checks)
        print('开发集预检通过',checks,flush=True)


if __name__=='__main__':
    main()
