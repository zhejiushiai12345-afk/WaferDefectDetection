"""Independent (arm, seed) jobs. The group order may differ, never the per-seed draw."""
from pathlib import Path
import numpy as np, json, csv, hashlib
ROOT=Path(__file__).resolve().parent; DATA=ROOT/'inputs'
N=16811; EPOCHS=30; PER=132; EPS=1e-8
LANES={42:['L0','O','C3-20','M','C1','C0','C2','C3-10','C3-30'],
       43:['O','C3-20','L0','C1','M','C2','C0','C3-30','C3-10']}
BASIC=('L0','M','C0')
def ensure(ok,why):
    if not ok:raise ValueError(str(why))
def load(p):return json.loads(p.read_text('utf-8-sig'))
def sha(path):
    with open(path,'rb') as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
        return h.hexdigest()
def lane(seed,select='all'):
    ensure(seed in LANES,'Seed must be 42 or 43')
    if select=='all':return LANES[seed].copy()
    if select=='base':return ['L0','M','C0'] if seed==42 else ['M','L0','C0']
    if select=='paired':return [g for g in LANES[seed] if g not in BASIC]
    out=[s.strip() for s in select.split(',')]
    ensure(len(out)==len(set(out)) and set(out)<=set(LANES[seed]),'Invalid or repeated jobs')
    return out
def read_npz(name):
    with np.load(DATA/name,allow_pickle=False) as f:return dict(f)
def batches(arm,e,seed,aug):
    ensure(arm in LANES[seed] and 1<=e<=EPOCHS,'Unknown task')
    n={'L0':0,'C3-10':1,'C3-30':3}.get(arm,2)
    t=(e-1)%3
    use=np.concatenate([np.flatnonzero(aug['block']==(t+j)%3) for j in range(n)]) if n else np.empty(0,dtype='int64')
    ords=aug['y'][use].sum(1)
    fill=(ords=={'C1':4,'C2':3}.get(arm,0)) | (arm=='C0')
    if arm=='M':legs=[0,0,0,len(use)]
    else:legs=[int(((ords==o)&~fill).sum()) for o in (3,4)]+[int(fill.sum()),0]
    real=np.random.default_rng(seed).permutation(N)[(np.arange(N-len(use))+(e-1)*5040)%N]
    # Input bank indices map to the primary raw images or the arm-specific stock.
    extra=np.where(fill,aug['fill'][use],N+use)
    order=np.random.default_rng([seed,e,20261216]).permutation(N)
    ids=np.r_[real,extra][order]
    return ids,real,use,[len(real),*legs]
def choose(rows):
    scores=np.array([q['ap6'] for q in rows],dtype=np.float64)
    ensure(len(scores)>0 and np.isfinite(scores).all() and ((scores>=0)&(scores<=1)).all(),'Invalid AP6')
    ensure([r['epoch'] for r in rows]==list(range(1,len(rows)+1)),'Epoch order')
    return rows[int(np.flatnonzero(scores.max()-scores<=EPS)[0])]
def audit(aug,plan):
    seen=set(); records=[]
    with plan.open(encoding='utf-8-sig',newline='') as f:
        budget={(r['组'],int(r['种子'])):r for r in csv.DictReader(f)}
    for seed in LANES:
        for g in lane(seed):
            ensure((g,seed) in budget and (g,seed) not in seen,g)
            seen.add((g,seed));entry=budget[g,seed]
            expected=[int(entry[k]) for k in ('常规原图每轮','三阶每轮','四阶每轮','二阶重复每轮','Mixup每轮')]
            base=np.zeros(N,int); count=np.zeros(5040,int)
            for e in range(1,31):
                ids,real,slots,nums=batches(g,e,seed,aug)
                ensure(nums==expected and len(ids)==N and len(np.unique(real))==len(real),'quota or duplicate')
                base[real]+=1;count[slots]+=1
                if e==2:ensure(base.min()>0,'incomplete coverage')
                ensure(np.all((ids>=0)&(ids<N+5040)),g)
                records.append([g,seed,e,*nums,hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()])
            ensure(np.all(count=={'L0':0,'C3-10':10,'C3-30':30}.get(g,20)),g)
            ensure((base.min(),base.max())=={'L0':(30,30),'C3-10':(26,28),'C3-30':(21,22)}.get(g,(23,25)),g)
        for e in range(1,31):
            ensure(np.array_equal(batches('O',e,seed,aug)[0],batches('C3-20',e,seed,aug)[0]),'source mismatch')
    ensure(seen==set(budget) and len(seen)==18,'Job coverage')
    return records
if __name__=='__main__':
    checks=audit(read_npz('aug.npz'),ROOT.parent/'主实验登记.csv')
    with (DATA/'draws.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['arm','seed','epoch','real','n3','n4','filler','mix','sha256']);w.writerows(checks)
    print('All',len(checks),'epoch quotas, source alignment, real and synthetic exposures verified.')
