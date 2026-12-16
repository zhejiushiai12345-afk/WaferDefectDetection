"""只读独立核对。使用正式归档中的原始输出和行号，不加载模型，不训练，不重新选轮。"""
from pathlib import Path
from hashlib import sha256
from math import comb, isclose, floor
import io, csv, zipfile, json
import numpy as np

RUN = '20261216T125217Z_387102d6'
ROOT = Path(__file__).resolve().parents[2]
D = ROOT/'04_数据与模型/Completion_v3/e8bf285e4192e269/正式测试/20261216T125217Z_387102d6'
FINGERPRINT = '6bd2b0947f129598746b6b7afa2dd4940a987f83da02cc1b4e9493c3d9c3068d'

def same(ok, message):
    if not ok:
        raise ValueError(message)

def checked(p, digest):
    b = p.read_bytes()
    same(sha256(b).hexdigest()==digest, str(p))
    return b

def table(name):
    with (D/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def equal(a,b):
    return isclose(float(a),float(b),rel_tol=1e-12,abs_tol=1e-10)

def code_labels(v):
    return '+'.join(k for k,flag in zip(names,v) if flag) or '无'

def prop_interval(x,q):
    rank=(len(x)-1)*q
    i=floor(rank)
    return x[i]+(x[i+1]-x[i])*(rank-i)

done=json.loads(checked(D/'complete.json',FINGERPRINT))
for name,digest in done['files'].items():
    checked(D/name,digest)
same(done['test_used'] and done['jobs']==36,'批次不完整')
summary=json.loads((D/'cloud/summary.json').read_bytes())
bundle=checked(D/'cloud'/summary['archive'],summary['archive_sha256'])
same(summary['run']==RUN and summary['finished']==36 and not summary['labels_loaded'],'云端凭据不符')
with np.load(D/'index.npz',allow_pickle=False) as idx:
    ids=idx['ids']
    y=idx['truth'].astype(bool)
    hashes=idx['matrix_sha']
    names=idx['labels'].tolist()
    byhash={}
    for h,i in zip(hashes,ids): byhash[h]=min(i,byhash.get(h,i))
    main=np.array([i==byhash[h] for i,h in zip(ids,hashes)])
    same(len(set(ids))==3802 and main.sum()==3702 and np.array_equal(main,idx['main']),'留图映射')
    same(not idx['development'].item(),'分区错误')
orders=y.sum(1)
level={'低阶':orders<=2,'三阶':orders==3,'四阶':orders==4}
same([int((x&main).sum()) for x in level.values()]==[2102,1200,400],'主表分母')
same([int(x.sum()) for x in level.values()]==[2102,1300,400],'附录分母')
combo=np.array([code_labels(t) for t in y])
pred, correct={},{}
with zipfile.ZipFile(io.BytesIO(bundle)) as z:
    for j in table('36项入选清单'):
        key=(j['selector'],j['arm'],j['seed'])
        f=j['item_id']+'.npz'
        with np.load(io.BytesIO(z.read(f)),allow_pickle=False) as a, np.load(D/'predictions'/f,allow_pickle=False) as b:
            same(str(a['weight_sha256'])==j['sha256'] and int(a['epoch'])==int(j['epoch']),'入选权重')
            same(np.array_equal(a['row'],np.arange(3802)) and np.array_equal(b['ids'],ids),'预测行序')
            logits=a['logits']
            same(np.array_equal(logits,b['logits']) and np.isfinite(logits).all(),'原始输出')
            pred[key]=(1/(1+np.exp(-logits.astype(float)))).astype(np.float32)>=.5
            correct[key]=np.all(y==pred[key],axis=1)
            same(np.array_equal(b['pred'],pred[key]) and np.array_equal(b['correct'],correct[key]),'解码')
same(len(pred)==36,'条目数')

def compare_metrics(t,mask):
    k=t['选模'],t['组别'],t['种子']
    n=int(mask.sum())
    v,p=y[mask],pred[k][mask]
    c=int(correct[k][mask].sum())
    same(int(t['图数'])==n and int(t['全对图数'])==c and equal(t['整图全对率(%)'],100*c/n),'全对数')
    if t['阶数']=='低阶':return
    missed=((v.astype(int)-p)==1).sum(0)
    extra=((p.astype(int)-v)==1).sum(0)
    both=(v&p).sum(1)
    jac=100*np.average(both/(v.sum(1)+p.sum(1)-both))
    same(equal(t['高阶Jaccard(%)'],jac) and equal(t['每百图漏报'],100*missed.sum()/n)
         and equal(t['每百图误报'],100*extra.sum()/n),'辅助指标')
    if '组合' in t:
        for prefix,errors in [('漏报',missed),('误报',extra)]:
            same([int(t[prefix+k]) for k in names]==errors.tolist() and
                 int(t[prefix+'标签数'])==errors.sum(),'组合错项')

for tag,keep in [('主表',main),('原始记录附录',np.ones_like(main))]:
    rows=table(tag+'逐模型')
    same(len(rows)==108,'逐模型行数')
    for t in rows:compare_metrics(t,keep&level[t['阶数']])
    means=table(tag+'双种子')
    same(len(means)==54,'均值行数')
    for t in means:
        r,g,k=t['选模'],t['组别'],t['阶数']
        mask=keep&level[k]
        numbers=[int(correct[r,g,s][mask].sum()) for s in ('42','43')]
        base=sum(int(correct[r,'L0',s][mask].sum()) for s in ('42','43'))
        net=sum(numbers)-base
        n=int(mask.sum())
        same(equal(t['均值(%)'],sum(numbers)*50/n) and equal(t['对L0均差(百分点)'],net*50/n),'均值差')
        if k=='低阶':
            same((t['低阶警戒']=='需解释')==(net*50 < -n),'警戒线')
combos=table('16组合')
same(len(combos)==576,'组合行数')
for t in combos:compare_metrics(t,main&(combo==t['组合']))
print('36 models | 136872 original rows | 133272 primary rows | 576 combination rows: PASS')

def paired(t,selection=False):
    k=t['阶数']
    m=main&level[k]
    if selection:
        a,b=[correct[r,t['组别'],t['种子']][m] for r in ('EMR','AP6')]
    else:
        a,b=[correct[t['选模'],t[g],t['种子']][m] for g in ('前组','后组')]
    n00,win,loss,n11=np.bincount(a.astype(int)+2*b.astype(int),minlength=4).tolist()
    same([int(t[f]) for f in ('同对','同错','纠正b','新增错误c','净增')]==
         [n11,n00,win,loss,win-loss] and equal(t['差值(百分点)'],100*(win-loss)/len(a)),'配对表')
    return win,loss

for t in table('组间配对'):paired(t)
for t in table('选轮配对'):paired(t,True)
tests=table('四项检验')
same(len(tests)==4 and {(t['选模'],t['前组'],t['后组'],t['阶数'],t['种子']) for t in tests}
     =={('AP6','C3-20','L0',l,s) for l in ('三阶','四阶') for s in ('42','43')},'正式检验族')
pvalues=[]
for t in tests:
    b,c=paired(t)
    p=min(1.,2*sum(comb(b+c,i) for i in range(min(b,c)+1))/2**(b+c))
    same(isclose(p,float(t['双侧精确p']),rel_tol=1e-11,abs_tol=0),'二项精确概率')
    pvalues.append(p)
for i,t in enumerate(tests):
    adjusted=min(1.,max(p*(4-j) for j,p in enumerate(sorted(pvalues)) if p<=pvalues[i]))
    same(isclose(adjusted,float(t['Holm校正p']),rel_tol=1e-11,abs_tol=0),'Holm 校正')
print('paired counts | binomial sums | Holm: PASS')

# 按同一排序和随机数流抽图，改用每张图被抽中次数构成的权重矩阵独立复算。
rng=np.random.default_rng(20261216)
ci=table('双种子差值区间')
same(len(ci)==24,'区间数')
for k in ('三阶','四阶'):
    rows=[t for t in ci if t['阶数']==k]
    m=main&level[k]
    n=int(m.sum())
    diff=[]
    for t in rows:
        gains=[correct[t['选模'],t['前组'],s].astype(int)-correct[t['选模'],t['后组'],s].astype(int)
               for s in ('42','43')]
        delta=[v[m].mean()*100 for v in gains]
        same(equal(delta[0],t['种子42差值']) and equal(delta[1],t['种子43差值'])
             and equal(sum(delta)/2,t['均差(百分点)']),'区间点估计')
        diff.append(gains[0]+gains[1])
    matrix=np.stack(diff,axis=1)
    totals=np.zeros((10000,len(rows)),dtype=np.int64)
    for label in sorted(set(combo[m])):
        block=sorted(np.flatnonzero(m&(combo==label)),key=lambda i:ids[i])
        same(len(block)==100,'组合分母')
        draw=rng.integers(100,size=(10000,100))
        freq=np.bincount((draw+100*np.arange(10000)[:,None]).ravel(),minlength=1_000_000).reshape(10000,100)
        totals+=freq@matrix[block]
    for col,t in enumerate(rows):
        distribution=np.sort(totals[:,col]*50/n)
        for field,q in [('95%下限',.025),('95%上限',.975)]:
            same(equal(t[field],prop_interval(distribution,q)),'区间端点')
print('24 paired 95% intervals (10000 resamples): PASS')
print('Receipt',FINGERPRINT,'|',len(done['files']),'verified files')
