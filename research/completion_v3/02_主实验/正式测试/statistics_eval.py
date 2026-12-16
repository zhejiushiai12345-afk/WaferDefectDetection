"""Paired statistics fixed in v1.0. Pure functions, no access to the original data."""

import numpy as np
from scipy.stats import binomtest

from protocol import (ARMS, LABELS, LEVELS, RULES, SEEDS, TRIALS, RNG_SEED,
                      check, csv_bytes, decode, labels)
from samples import COMBOS

PRIMARY = 'C3-20'
CONTRASTS = [(PRIMARY,g) for g in ['L0','O','C1','C2','C3-10']] + [('C3-30',PRIMARY)]
DESCRIPTIVE = [(PRIMARY,'M'), (PRIMARY,'C0'), ('O','L0')]
METRIC_NAMES = ['整图全对率(%)','高阶Jaccard(%)','每百图漏报','每百图误报']


def holm(pvalues):
    """Stable order, running maximum and inverse permutation."""
    p = np.asarray(pvalues,dtype=float)
    check(p.ndim==1 and p.size and np.isfinite(p).all() and np.all((p>=0)&(p<=1)), 'p 值异常')
    order = np.argsort(p,kind='stable')
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1,np.maximum.accumulate(p[order]*np.arange(p.size,0,-1)))
    return adjusted.tolist()


def exact(b,c):
    check(b>=0 and c>=0,'负计数')
    return float(binomtest(b,b+c,0.5,alternative='two-sided').pvalue) if b+c else 1.0


def warn(delta_count,n_per_seed):
    # Integer arithmetic: exactly -1 pp never triggers the warning.
    return 100*int(delta_count) < -2*int(n_per_seed)


def pairing(front,back):
    check(front.dtype==back.dtype==bool and front.shape==back.shape and front.ndim==1
          and len(front)>0,'比较必须逐图对齐')
    both = int((front & back).sum())
    neither = int((~front & ~back).sum())
    b,c = int((front & ~back).sum()),int((~front & back).sum())
    check(both+neither+b+c==len(front) and b-c==int(front.sum())-int(back.sum()),'配对恒等式')
    return [both,neither,b,c,b-c,100*(b-c)/len(front)]


def metrics(truth,pred,high):
    correct = int(np.all(truth==pred,axis=1).sum())
    n = len(pred)
    base = [n,correct,100*correct/n]
    if not high:
        return base+[None]*3
    union = (truth|pred).sum(1)
    check(np.all(union>0),'高阶空集')
    jac = 100*float(np.mean((truth&pred).sum(1)/union))
    return base+[jac,100*int((truth & ~pred).sum())/n,100*int((pred & ~truth).sum())/n]


def bootstrap(idx,correct):
    """One shared draw per stratum. Work in counts to preserve exact pairing between seeds."""
    rng = np.random.default_rng(RNG_SEED)
    cis = []
    pairs = [(r,a,b) for r in RULES for a,b in CONTRASTS]
    differences = np.stack([[correct[r,a,s].astype(np.int8)-correct[r,b,s]
                             for s in SEEDS] for r,a,b in pairs])
    both = differences.sum(1,dtype=np.int8)
    for lev,ii in list(idx.groups())[1:]:
        counts = np.zeros((len(pairs),TRIALS),dtype=np.int32)
        for combo in sorted(set(idx.combo[ii])):
            block = ii[idx.combo[ii]==combo]
            block = block[np.argsort(idx.ids[block])]
            check(len(block)==100,'分层抽样数量')
            draw = rng.integers(0,len(block),size=(TRIALS,len(block)))
            for k,values in enumerate(both[:,block]):
                counts[k] += values[draw].sum(1,dtype=np.int32)
        for k,(rule,a,b) in enumerate(pairs):
            d = differences[k][:,ii].sum(1).astype(int)
            delta = int(d.sum())*50/len(ii)
            lo,hi = np.quantile(counts[k]*50/len(ii),[.025,.975],method='linear')
            cis.append([rule,a,b,lev,len(ii),int(d[0])*100/len(ii),int(d[1])*100/len(ii),
                        delta,float(lo),float(hi)])
    return cis


def compare(idx,correct):
    comparisons, selectors, tests = [],[],[]
    for lev,ii in idx.groups():
        for r in RULES:
            for front,back in CONTRASTS+DESCRIPTIVE:
                for seed in SEEDS:
                    counts = pairing(correct[r,front,seed][ii],correct[r,back,seed][ii])
                    comparisons.append([r,front,back,lev,seed,len(ii),*counts])
                    if r=='AP6' and (front,back)==CONTRASTS[0] and lev!='低阶':
                        tests.append([f'T{len(tests)+1:02d}',r,front,back,lev,seed,len(ii),
                                      *counts,exact(*counts[2:4])])
        for g in ARMS:
            for seed in SEEDS:
                selectors.append([g,seed,lev,len(ii),*pairing(correct['EMR',g,seed][ii],
                                                            correct['AP6',g,seed][ii])])
    check(len(tests)==4,'检验族必须恰好四项')
    for row,p in zip(tests,holm([t[-1] for t in tests])):
        change = row[-2]
        row.extend([p,'显著提高' if p<.05 and change>0 else '显著下降' if p<.05 else '未显著'])
    return comparisons,selectors,tests


def by_image(idx,preds,correct):
    for g in ARMS:
        for s in SEEDS:
            a,e = ('AP6',g,s),('EMR',g,s)
            for i,sid in enumerate(idx.ids):
                yield [g,s,sid,int(idx.main[i]),idx.level[i],idx.combo[i],
                       labels(preds[a][i]),labels(preds[e][i]),int(correct[a][i]),int(correct[e][i])]


def analyze(idx,jobs,logits):
    """Return reproducible CSV payloads and numeric data for validation without source images."""
    check(len(jobs)==len(logits)==36 and {j.key for j in jobs}==logits.keys(),'预测不齐')
    preds,correct,overview,means,combos = {},{},{},{},[]
    detail = {False:[],True:[]}
    combo_ix = {name:np.flatnonzero(idx.main & (idx.combo==name)) for name in COMBOS}
    for j in jobs:
        p = decode(logits[j.key])[1]
        idx.validate_pred(p)
        preds[j.key] = p
        correct[j.key] = np.all(idx.truth==p,axis=1)
        for raw in detail:
            for lev,ii in idx.groups(raw):
                m = metrics(idx.truth[ii],p[ii],lev!='低阶')
                detail[raw].append([*j.key,j.epoch,lev,*m])
                overview[raw,*j.key,lev] = m
        for name,ii in combo_ix.items():
            y,q = idx.truth[ii],p[ii]
            fn,fp = (y&~q).sum(0),(q&~y).sum(0)
            combos.append([*j.key,j.epoch,idx.level[ii[0]],name,*metrics(y,q,True),
                           int(fn.sum()),int(fp.sum()),*fn.tolist(),*fp.tolist()])
    for raw in detail:
        means[raw] = []
        for r in RULES:
            for g in ARMS:
                for lev in LEVELS:
                    x,z = [overview[raw,r,g,s,lev] for s in SEEDS]
                    check(x[0]==z[0],'种子分母不符')
                    net = x[1]+z[1]-sum(overview[raw,r,'L0',s,lev][1] for s in SEEDS)
                    flag = ('需解释' if warn(net,x[0]) else '未触发') if lev=='低阶' else ''
                    avgs = [(u+v)/2 if u is not None else None for u,v in zip(x[3:],z[3:])]
                    means[raw].append([r,g,lev,x[0],x[1],z[1],x[2],z[2],
                                       50*(x[1]+z[1])/x[0],net,50*net/x[0],flag,*avgs])
    c,s,t = compare(idx,correct)
    intervals = bootstrap(idx,correct)
    files = {}
    for raw,tag in [(False,'主表'),(True,'原始记录附录')]:
        files[tag+'逐模型.csv'] = csv_bytes(['选模','组别','种子','轮次','阶数','图数','全对图数',
                                          *METRIC_NAMES],detail[raw])
        files[tag+'双种子.csv'] = csv_bytes(['选模','组别','阶数','各种子分母','42全对数','43全对数',
             '42全对率(%)','43全对率(%)','均值(%)','对同规则L0净增次数','对L0均差(百分点)','低阶警戒',
             *METRIC_NAMES[1:]],means[raw])
    files['16组合.csv'] = csv_bytes(['选模','组别','种子','轮次','阶数','组合','图数','全对图数',
             *METRIC_NAMES,'漏报标签数','误报标签数',*['漏报'+k for k in LABELS],*['误报'+k for k in LABELS]],combos)
    count_headers = ['图数','同对','同错','纠正b','新增错误c','净增','差值(百分点)']
    pair_headers = ['选模','前组','后组','阶数','种子',*count_headers]
    files['组间配对.csv'] = csv_bytes(pair_headers,c)
    files['选轮配对.csv'] = csv_bytes(['组别','种子','阶数',*count_headers],s)
    files['选轮逐图对照.csv'] = csv_bytes(['组别','种子','样本ID','主表保留','阶数','真值','AP6预测','EMR预测',
                                        'AP6全对','EMR全对'],by_image(idx,preds,correct))
    files['双种子差值区间.csv'] = csv_bytes(['选模','前组','后组','阶数','唯一图数','种子42差值','种子43差值',
                                        '均差(百分点)','95%下限','95%上限'],intervals)
    files['四项检验.csv'] = csv_bytes(['编号',*pair_headers,'双侧精确p','Holm校正p','判定'],t)
    result = dict(overview=overview,means=means,combos=combos,intervals=intervals,tests=t,
                  preds=preds,correct=correct,comparisons=c)
    return files,result
