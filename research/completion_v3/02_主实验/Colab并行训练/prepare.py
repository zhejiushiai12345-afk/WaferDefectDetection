"""Offline input builder for Completion_v3. Dataset slices are independent from the legacy trainers."""
from pathlib import Path
import csv, json, sys, hashlib, os
from collections import Counter,defaultdict
from types import SimpleNamespace
from functools import lru_cache
import numpy as np
from scipy import ndimage as nd
K=Path(__file__).resolve().parent; B=K.parent; P=B.parent
R=P/'03_代码与复现/WaferDefectDetection'; D=P/'04_数据与模型'
sys.path.insert(0,str(R))
from research.order34.pools import components, dense, PAIRS, require
from src.dataset import label_to_fine_class,hash_wafer
from src.augment import build_soft_mix_manifest
from src.losses import compute_pos_weight
OUT=K/'inputs'; QA=K/'质检'; SEED=20261216
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def tab(f):
    with f.open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def put(f,x):f.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def write(f,rows):
    with f.open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,list(rows[0]));w.writeheader();w.writerows(rows)
def source():
    raw=D/'data/raw.npz';sp=R/'splits/standard.json';cg=R/'splits/comp_gen.json'
    for f,digest in [(raw,'03c886504193eb532180811a2c5d57b169614623ad1bb11da51b30fe8b5df5c9'),(sp,'d817d9e495a20a22a9cf327fd9ab6063f66739bbed6a1f0c2319531208b8bfd3'),(cg,'282b293ded465bc19b204bdc4f77d76d8750d7650f8da39e9cf792a9789f60dc'),(B/'主实验登记.csv','1e917c4e3a957a76482dd305d0d95f636a7f1d0962647487284548989d8f726e'),(B/'study_index.json','8c5b23912c744a29d6d9a9887ab229e2c0a3571f1ce6aca2641edbec2f7d7b7f')]:
        require(sha(f)==digest,str(f))
    with np.load(raw,allow_pickle=False) as z:
        ix={str(k):i for i,k in enumerate(z['sample_ids'])}
        s=read(sp);y=z['y']
        def keep(ids):
            return [t for t in ids if y[ix[t]].sum()<=2]
        train=keep(s['train_ids']);val=keep(s['val_ids'])
        require(len(set(train))==len(train)==16811 and len(set(val))==len(val)==2102,'split size')
        require(set(val)==set(read(cg)['val_ids']) and set(val).isdisjoint(train),'split overlap')
        ids=train+val;take=[ix[k] for k in ids]; w=z['wafers'][take]; y=y[take].astype('float32')
        require([hash_wafer(a) for a in w]==z['matrix_hashes'][take].tolist(),'input matrices changed')
    dig=[hash_wafer(a) for a in w]
    require(len(set(dig[:16811]))==16791 and len(set(dig[16811:]))==2098 and len(set(dig))==18889,'source hashes')
    for arr,sizes in [(y[:16811],[800,5611,10400]),(y[16811:],[100,702,1300])]:
        require(np.bincount(arr.sum(1).astype(int)).tolist()==sizes,'split strata')
    tr=SimpleNamespace(sample_ids=train,id_to_index={s:i for i,s in enumerate(train)},wafers=w[:16811],
       y=y[:16811],orders=y[:16811].sum(1).astype(int),fine_classes=[label_to_fine_class(a) for a in y[:16811]])
    np.savez_compressed(OUT/'low.npz',ids=train,w=tr.wafers,y=tr.y,val_ids=val,vw=w[16811:],vy=y[16811:],pos=compute_pos_weight(tr.y))
    return tr
def build(d):
    rng=np.random.default_rng(SEED)
    bids=defaultdict(list)
    for i,c in enumerate(d.fine_classes):bids[c].append(i)
    valid=d.wafers[bids['Normal'][0]]!=0
    require(valid.sum()==2061,'disk')
    raw_hash={hash_wafer(w) for w in d.wafers}
    raw_hash.update(hash_wafer(np.where(valid,w,0)) for w in d.wafers)
    seen=[set(),set()]; usage=Counter();excluded={}; rejects=Counter(); failed=[]
    @lru_cache(None)
    def info(i):
        w=d.wafers[i]; bad=(w==2)&valid
        require(np.all(w[valid]!=0),'disk hole')
        masks,fb=components(w,d.fine_classes[i],valid)
        ok='S' not in fb and min(int(m.sum()) for m in masks.values())>=5
        if not ok:excluded[d.sample_ids[i]]='scratch_fallback' if 'S' in fb else 'support_under_5'
        return bad,masks,np.logical_or.reduce(list(masks.values())),dense(bad),fb,ok,int(((w==2)&~valid).sum())
    def choices(c):
        ids=[i for i in bids[c] if info(i)[5]]
        rng.shuffle(ids)
        return sorted(ids,key=lambda x:usage[x])
    rows=[]; arrays=defaultdict(list)
    for g,p in PAIRS:
        # Same H2 convention for every target. Keep the full center/edge side.
        gs,ps=choices(g),choices(p)
        used=set();localrows=[]
        for j in ps:
            pf,pm,fg,_,pfb,_,pc=info(j)
            for i in gs:
                if i in used:continue
                gf,gm,_,gd,gfb,_,gc=info(i)
                pn={k:int((m&~gf).sum()) for k,m in pm.items()}
                gn={k:int((m&gd&~pf).sum()) for k,m in gm.items()}
                label=np.maximum(d.y[i],d.y[j])
                target=label_to_fine_class(label)
                require(label.sum()==d.orders[i]+d.orders[j] and label.sum() in (3,4),'label overlap')
                why=''
                if min(pn.values())<5 or min(gn.values())<3:why='insufficient_support'
                else:
                    a=valid.astype('uint8')+(gf|fg).astype('uint8')
                    b=valid.astype('uint8')+(gf|pf).astype('uint8')
                    keys=[hash_wafer(a),hash_wafer(b)]
                    if any(h in raw_hash or h in known for h,known in zip(keys,seen)):why='duplicate'
                if why:
                    rejects[why]+=1; failed.append([target,d.sample_ids[i],d.sample_ids[j],why]);continue
                break
            else:continue
            for h,known in zip(keys,seen):known.add(h)
            used.add(i);usage[i]+=1;usage[j]+=1
            localrows.append((dict(target=target,order=int(label.sum()),host_id=d.sample_ids[i],host=g,donor_id=d.sample_ids[j],donor=p,
                local_hash=keys[0],or_hash=keys[1],min_new=min(pn.values()),min_dense=min(gn.values()),overlap=float((fg&gf).sum()/fg.sum()),
                fallback='+'.join(gfb+pfb),host_clipped=gc,donor_clipped=pc,
                added_per_class=json.dumps(pn,sort_keys=True),host_dense=json.dumps(gn,sort_keys=True)),i,j,a,b,label,fg))
            if len(localrows)==315:break
        print('Pair coverage',g,p,len(localrows),flush=True)
        require(len(localrows)==315,f'Shortage {g} {p} {len(localrows)}')
        rng.shuffle(localrows)
        for k,(row,i,j,a,b,label,fg) in enumerate(localrows):
            row.update(slot=len(rows),block=k//105)
            rows.append(row)
            for name,v in [('local',a),('union',b),('y',label),('donor_mask',fg),('host',i),('donor',j),('block',k//105)]:
                arrays[name].append(v)
    values={key:np.asarray(items) for key,items in arrays.items()}
    require(len(rows)==5040 and len({r['target'] for r in rows})==16,'pool')
    require(all(len(x)==5040 for x in seen),'duplicate maps')
    write(OUT/'pairs.csv',rows)
    put(QA/'排除记录.json',dict(source=excluded,rejected_counts=dict(rejects),failed_attempts=failed))
    with (QA/'源图使用.csv').open('w',encoding='utf-8-sig',newline='') as f:
        csv.writer(f).writerows([['训练ID','原始类别','在合成库存中的出现次数']]+[[sid,d.fine_classes[i],usage[i]] for i,sid in enumerate(d.sample_ids)])
    # Reuse the original strict-mask and low-order Mixup policy on the new train split.
    mix=build_soft_mix_manifest(d,d.sample_ids,'mixup',ratio=5040/len(d.sample_ids),alpha=.4,seed=SEED)['pairs']
    require(len(mix)==5040,'mix count')
    values.update(ma=np.array([d.id_to_index[r['source_id_a']] for r in mix]),mb=np.array([d.id_to_index[r['source_id_b']] for r in mix]),
                  lam=np.array([r['lam'] for r in mix],dtype='float32'))
    doubles=sorted(c for c in bids if '+' in c)
    require(len(doubles)==13 and all(len(bids[c])==800 for c in doubles),'second-order counts')
    pools={c:list(rng.permutation(bids[c])) for c in doubles}
    fill=np.zeros(5040,dtype='int64');index=0
    for block in range(3):
        for order in [3,4]:
            slots=np.flatnonzero((values['block']==block)&(values['y'].sum(1)==order));rng.shuffle(slots)
            for slot in slots:
                fill[slot]=pools[doubles[index%13]].pop();index+=1
    require(len(set(fill))==5040 and d.orders[fill].min()==2,'filler')
    values['fill']=fill
    write(OUT/'alternatives.csv',[dict(slot=k,filler_id=d.sample_ids[fill[k]],mix_a=mix[k]['source_id_a'],mix_b=mix[k]['source_id_b'],mix_lambda=mix[k]['lam']) for k in range(5040)])
    np.savez_compressed(OUT/'aug.npz',**values)
    print('Pool OK',len(rows),'sources',len(usage),'max repeat',max(usage.values()),'excluded',len(excluded))
if __name__=='__main__':
    OUT.mkdir(exist_ok=True);QA.mkdir(exist_ok=True)
    require(not (OUT/'aug.npz').exists(),'Inputs already built. Keep this version and use a new directory for a new release.')
    train=source();print('Training-only inputs selected',flush=True)
    build(train)
