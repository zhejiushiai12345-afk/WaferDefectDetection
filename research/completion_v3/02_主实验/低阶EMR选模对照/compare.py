"""Offline paired comparisons at 0.50 and a fixed-checkpoint threshold sensitivity check."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, multilabel_confusion_matrix, jaccard_score

from select_emr import HERE, OUT, THRESHOLDS, ap, check, write_csv, write_json, save_new
from infer_emr import BASE, dev, frozen, baseline
from src.evaluate import decode_predictions, sigmoid

LEVELS = ('低阶','三阶','四阶')
RULES = ('AP6','EMR')
N = [2102,1200,400]


def validate(run, sha):
    lock, orig = frozen(run, sha)
    baseline()
    done = json.loads((run/'complete.json').read_bytes())
    proto = json.loads((run/'protocol.json').read_bytes())
    check(done['selection_sha256']==proto['selection_sha256']==sha and
          done['protocol_sha256']==dev.file_sha(run/'protocol.json') and not proto['test_used'] and
          proto['threshold']==.5 and proto['script_sha256']==dev.file_sha(HERE/'infer_emr.py') and
          set(done['predictions'])=={f"{j['arm']}_{j['seed']}.npz" for j in lock['jobs']},'run integrity')
    for name, h in done['predictions'].items():
        check(h==dev.file_sha(run/'predictions'/name),name)
    idx,_ = dev.inputs(orig)
    with np.load(BASE/'index.npz',allow_pickle=False) as a:
        check(all(np.array_equal(a[k],v) for k,v in idx.items()),'index mismatch')
    with (run/'低阶逐轮.csv').open(encoding='utf-8-sig',newline='') as f:
        curves=list(csv.DictReader(f))
    check(len(curves)==540,'low curves')
    for j in lock['jobs']:
        v=[r for r in curves if r['组别']==j['arm'] and int(r['种子'])==j['seed']]
        counts=[int(r['全对数']) for r in v]
        check([int(r['轮次']) for r in v]==list(range(1,31)) and
              counts.index(max(counts))+1==j['epoch'] and max(counts)==j['low_exact'] and
              counts[j['ap_epoch']-1]==j['ap_low_exact'] and
              [i+1 for i,n in enumerate(counts) if n==max(counts)]==j['tied_epochs'], 'selection')
    return idx,lock['jobs'],orig['jobs']


def decisions(logits):
    scores=sigmoid(logits)
    raw=decode_predictions(logits,mode='raw')
    v=[]
    for t in THRESHOLDS:
        p=(scores>=np.float32(t))
        if t==.5:
            check(np.array_equal(raw,p) and np.array_equal(logits>=0,p),'0.5 decisions')
        if v:
            check(np.all(p<=v[-1]),'positive label monotonicity')
        v.append(p)
    return v


def statistics(y,p,k):
    n=len(y)
    correct=np.all(y==p,axis=1)
    exact=int(correct.sum())
    fn,fp=int((y&~p).sum()),int((p&~y).sum())
    check(n==N[k] and accuracy_score(y,p)==exact/n,'EMR')
    mat=multilabel_confusion_matrix(y,p).sum(0)
    check(fn==mat[1,0] and fp==mat[0,1],'FP/FN')
    jac=None
    if k>0:
        jac=float(((y&p).sum(1)/(y|p).sum(1)).mean())
        check(abs(jac-jaccard_score(y,p,average='samples'))<1e-12,'Jaccard')
    return dict(n=n,correct=exact,emr=100*exact/n,fn=fn,fp=fp,fn100=100*fn/n,fp100=100*fp/n,
                jac=(100*jac if jac is not None else None)),correct


def evaluate(run,sha):
    idx,jobs,old_jobs=validate(run,sha)
    with (BASE/'逐模型分阶.csv').open(encoding='utf-8-sig',newline='') as f:
        prev={(r['组别'],int(r['种子']),r['阶数']):int(r['全对图数']) for r in csv.DictReader(f)}
    nlow=len(idx['low_ids'])
    y=np.concatenate([idx['low_truth'],idx['truth']]).astype(bool)
    ids=np.concatenate([idx['low_ids'],idx['ids']])
    masks=[y.sum(1)<=2,y.sum(1)==3,y.sum(1)==4]
    check([int(mask.sum()) for mask in masks]==N and len(set(ids))==sum(N),'levels')
    per, long, pairs, samples=[],[],[],[]
    for new,old in zip(jobs,old_jobs):
        arm,seed=new['arm'],new['seed']
        name=f'{arm}_{seed}.npz'
        item=dict(arm=arm,seed=seed,epochs=[old['epoch'],new['epoch']],ties=new['tied_epochs'],values=[])
        middle=[]
        for rule,folder,job in zip(RULES,[BASE,run/'predictions'],[old,new]):
            with np.load(folder/name,allow_pickle=False) as v:
                check(str(v['weight_sha256'])==job['sha256'] and all(v[t].item()==job[t] for t in ['arm','seed','epoch']), 'identity')
                if rule=='EMR':
                    check(str(v['low_archive_sha256'])==new['low_archive_sha256'], 'archive identity')
                preds=decisions(np.concatenate([v['low_logits'],v['logits']]))
                check(np.array_equal(preds[1],np.concatenate([v['low_pred'],v['pred']])), 'decoding')
            middle.append(preds[1])
            by_threshold=[]
            for t,p in zip(THRESHOLDS,preds):
                by_level=[]
                for k,mask in enumerate(masks):
                    r,_=statistics(y[mask],p[mask],k)
                    if t==.5 and rule=='AP6':
                        check(r['correct']==prev[arm,seed,LEVELS[k]],'prior AP6')
                    if t==.5 and k==0:
                        check(r['correct']==new['ap_low_exact' if rule=='AP6' else 'low_exact'],'low')
                    long.append([arm,seed,rule,job['epoch'],t,LEVELS[k]]+[r[h] for h in ('n','correct','emr','jac','fn','fp','fn100','fp100')])
                    by_level.append(r)
                by_threshold.append(by_level)
            item['values'].append(by_threshold)
        before,after=middle
        a,b=(np.all(p==y,axis=1) for p in middle)
        item['corrected']=[]
        item['lost']=[]
        for k,m in enumerate(masks):
            a0,a1=int(a[m].sum()),int(b[m].sum())
            fixed,lost=int((m & ~a & b).sum()),int((m & a & ~b).sum())
            check(fixed-lost==a1-a0,'net identity')
            item['corrected'].append(fixed)
            item['lost'].append(lost)
            pairs.append([arm,seed,*item['epochs'],LEVELS[k],N[k],a0,a1,fixed,lost,a1-a0,
                          100*a0/N[k],100*a1/N[k],100*(a1-a0)/N[k]])
        per.append(item)
        for k,m in enumerate(masks):
            for i in np.flatnonzero(m):
                def text(bits):
                    return '+'.join(l for l,v in zip(dev.CLASSES,bits) if v) or '无'
                samples.append([arm,seed,LEVELS[k],ids[i],text(y[i]),text(before[i]),text(after[i]),int(a[i]),int(b[i])])
    check(len(samples)==18*3702 and len(long)==324 and len(pairs)==54,'coverage')
    write_csv(run/'各模型对照.csv',['组别','种子','AP6轮','EMR轮','阶数','图数','AP6全对','EMR全对','纠正','新增错误','净增加','AP6全对率(%)','EMR全对率(%)','差值(百分点)'],pairs)
    write_csv(run/'固定模型阈值对照.csv',['组别','种子','选模','入选轮','阈值','阶数','图数','全对图数','全对率(%)','高阶Jaccard(%)','漏报标签','误报标签','每百图漏报标签','每百图误报标签'],long)
    write_csv(run/'逐图对照.csv',['组别','种子','阶数','样本ID','真实标签','AP6预测','EMR预测','AP6全对','EMR全对'],samples)
    avg=[]
    for arm in ap.ARMS:
        subset=[i for i in per if i['arm']==arm]
        check(sorted(i['seed'] for i in subset)==[42,43],'seed coverage')
        for k in range(3):
            a,b=[sum(i['values'][q][1][k]['correct'] for i in subset)*50/N[k] for q in range(2)]
            diff=[(i['values'][1][1][k]['correct']-i['values'][0][1][k]['correct'])*100/N[k] for i in subset]
            avg.append([arm,LEVELS[k],a,b,b-a,*diff])
    write_csv(run/'两种子均值对照.csv',['组别','阶数','AP6均值(%)','EMR均值(%)','差值(百分点)','种子42差值(百分点)','种子43差值(百分点)'],avg)
    return per


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    parser.add_argument('selection_sha256')
    args=parser.parse_args()
    run=OUT/args.run
    per=evaluate(run,args.selection_sha256)
    page=(HERE/'report.html.in').read_text(encoding='utf-8')
    page=page.replace('%%ENTRIES%%',json.dumps(per,separators=(',',':'),allow_nan=False)).replace('%%RUN%%',run.name)
    save_new(run/'AP6与EMR选模对照.html',page.encode())
    files=['complete.json','选轮对照.csv','低阶逐轮.csv','各模型对照.csv','固定模型阈值对照.csv',
           '逐图对照.csv','两种子均值对照.csv','AP6与EMR选模对照.html']
    write_json(run/'report.json',dict(files={n:dev.file_sha(run/n) for n in files},
               source={n:dev.file_sha(HERE/n) for n in ['select_emr.py','infer_emr.py','compare.py','report.html.in']},
               selection=args.selection_sha256, paired_models=18,paired_records=66636,
               test_used=False, thresholds_descriptive_only=THRESHOLDS))
    print('CHECKED 540 epochs, 18 paired selections, 66,636 paired predictions and 324 threshold/level rows')


if __name__=='__main__':
    main()
