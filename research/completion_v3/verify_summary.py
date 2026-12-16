"""Check aggregate results using the standard library only. All inputs are read-only."""
from pathlib import Path
import csv
import hashlib
import json
import math

HERE = Path(__file__).resolve().parent
PLAN = HERE/'01_研究主线/正式测试实施方案_20261216'
OUT = HERE/'04_数据与模型/Completion_v3/e8bf285e4192e269/正式测试/20261216T125217Z_387102d6'
SEEDS = ('42','43')
GROUPS = ('L0','M','C0','O','C1','C2','C3-10','C3-20','C3-30')
RULES = ('AP6','EMR')
LEVELS = ('低阶','三阶','四阶')


def require(ok, name):
    if not ok:
        raise ValueError(name)


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def metric(x,y):
    return math.isclose(float(x),y,abs_tol=1e-10,rel_tol=1e-12)


def verify():
    manifest = json.loads((HERE/'files.sha256.json').read_bytes())
    for name, digest in manifest.items():
        path = (HERE/name).resolve()
        require(path.is_relative_to(HERE) and hashlib.sha256(path.read_bytes()).hexdigest()==digest,name)
    train=read(HERE/'02_主实验/00_按计划查阅/03_训练/18次训练与选轮.csv')
    curves=read(HERE/'02_主实验/Colab并行训练/inputs/draws.csv')
    slots={(g,s) for g in GROUPS for s in SEEDS}
    require(len(train)==18 and {(t['组别'],t['种子']) for t in train}==slots,'训练覆盖')
    require(len(curves)==540 and {(t['arm'],t['seed'],int(t['epoch'])) for t in curves}
            =={(g,s,e) for g,s in slots for e in range(1,31)},'逐轮记录')
    require(all(sum(int(t[k]) for k in ('real','n3','n4','filler','mix'))==16811 for t in curves),'训练位置')
    sel=read(PLAN/'36项入选清单.csv')
    jobs={(t['selector'],t['arm'],t['seed']):t['epoch'] for t in sel}
    require(len(sel)==len(jobs)==len({t['sha256'] for t in sel})==36,'入选数')
    require(all(t['threshold']=='0.5' and t['version']=='e8bf285e4192e269' for t in sel),'版本和阈值')
    for t in train:
        g,s=t['组别'],t['种子']
        require(t['记录轮数']=='30' and jobs['AP6',g,s]==t['AP6主选轮'] and
                jobs['EMR',g,s]==t['EMR探索轮'],'选轮')
    for tag,denoms in [('原始记录附录',(2102,1300,400)),('主表',(2102,1200,400))]:
        n=dict(zip(LEVELS,denoms))
        models=read(OUT/(tag+'逐模型.csv'))
        ok={}
        for t in models:
            key=t['选模'],t['组别'],t['种子']
            l=t['阶数']
            v=int(t['全对图数'])
            require(t['轮次']==jobs[key] and int(t['图数'])==n[l] and 0<=v<=n[l]
                    and metric(t['整图全对率(%)'],v*100/n[l]),'分阶')
            ok[(*key,l)]=v
        require(len(models)==len(ok)==108,'分阶行数')
        means=read(OUT/(tag+'双种子.csv'))
        require(len(means)==len({(v['选模'],v['组别'],v['阶数']) for v in means})==54,'双种子行数')
        for t in means:
            r,g,l=t['选模'],t['组别'],t['阶数']
            correct=[ok[r,g,s,l] for s in SEEDS]
            net=sum(correct)-sum(ok[r,'L0',s,l] for s in SEEDS)
            require([int(t[s+'全对数']) for s in SEEDS]==correct and int(t['各种子分母'])==n[l]
                    and metric(t['均值(%)'],sum(correct)*50/n[l]) and metric(t['对L0均差(百分点)'],net*50/n[l]),'均值')
            if l=='低阶':
                require((t['低阶警戒']=='需解释')==(50*net < -n[l]),'低阶警戒')
    rows=read(OUT/'16组合.csv')
    require(len(rows)==576,'组合行数')
    for r,g,s in jobs:
        for lev in LEVELS[1:]:
            items=[v for v in rows if (v['选模'],v['组别'],v['种子'],v['阶数'])==(r,g,s,lev)]
            require(len({v['组合'] for v in items})==len(items)==n[lev]//100 and
                    all(int(v['图数'])==100 for v in items) and
                    sum(int(v['全对图数']) for v in items)==ok[r,g,s,lev],'组合汇总')
    bands=read(OUT/'双种子差值区间.csv')
    require(len(bands)==len({(v['选模'],v['前组'],v['后组'],v['阶数']) for v in bands})==24,'区间数')
    for t in bands:
        r,a,b,l=t['选模'],t['前组'],t['后组'],t['阶数']
        dx=[100*(ok[r,a,s,l]-ok[r,b,s,l])/n[l] for s in SEEDS]
        require(metric(t['均差(百分点)'],sum(dx)/2) and all(metric(t['种子'+s+'差值'],v) for s,v in zip(SEEDS,dx))
                and float(t['95%下限'])<=float(t['95%上限']),'区间点估计')
    tests=read(OUT/'四项检验.csv')
    require(len(tests)==4 and {(t['阶数'],t['种子']) for t in tests}=={(l,s) for l in LEVELS[1:] for s in SEEDS},'检验范围')
    ps=[]
    for t in tests:
        s,l=t['种子'],t['阶数']
        b,c=int(t['纠正b']),int(t['新增错误c'])
        require((t['选模'],t['前组'],t['后组'])==('AP6','C3-20','L0') and
                b+c+int(t['同错'])+int(t['同对'])==n[l] and
                b-c==int(t['净增'])==ok['AP6','C3-20',s,l]-ok['AP6','L0',s,l],'配对计数')
        p=min(1.,2*sum(math.comb(b+c,i) for i in range(min(b,c)+1))/2**(b+c))
        require(math.isclose(p,float(t['双侧精确p']),rel_tol=1e-11,abs_tol=0),'双侧概率')
        ps.append(p)
    for i,t in enumerate(tests):
        adjusted=min(1.,max(p*(4-j) for j,p in enumerate(sorted(ps)) if p<=ps[i]))
        require(math.isclose(adjusted,float(t['Holm校正p']),rel_tol=1e-11,abs_tol=0),'Holm')
    print(f"PASS | {len(manifest)} files | 18 runs | 540 epochs | 36 selections | 576 combinations | 24 estimates | 4 exact tests")


if __name__=='__main__':
    verify()
