"""Offline audit of the 2026-12-16 development records. No training or Drive access.
The default invocation is read-only. --create materializes missing local evidence tables only.
"""
import argparse
import csv
import hashlib
import io
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
root = here.parents[1]
exp = root/'02_主实验'
lane = exp/'Colab并行训练'
version = 'e8bf285e4192e269'
store = root/'04_数据与模型/Completion_v3'/version
a = store/'AP6'
replay = a/'核验记录/20261216T085437Z_6942e38e'
base = a/'高阶开发评价/20261216T093252Z'
other = store/'低阶EMR选模对照/20261216T095237Z'
groups = ['L0','M','C0','O','C1','C2','C3-10','C3-20','C3-30']
classes = ['C','D','EL','ER','L','NF','S','R']
seeds = [42,43]
rules = ['AP6','EMR']
files = {}
tables = {}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(path, want=None):
    name = path.relative_to(root).as_posix()
    if name not in files:
        with path.open('rb') as stream:
            files[name] = hashlib.file_digest(stream,'sha256').hexdigest()
    if want:
        require(files[name]==want, name)
    return files[name]


def doc(path):
    digest(path)
    return json.loads(path.read_bytes())


def readcsv(path):
    digest(path)
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def table(name, columns, rows):
    buf=io.StringIO(newline='')
    out=csv.writer(buf)
    out.writerow(columns)
    out.writerows(rows)
    tables[name]=buf.getvalue().encode('utf-8-sig')


def validate():
    digest(base/'report.json','4b86e4098b9223e8ce1d3867fff8b81841220a26082e80b4eb8bc744cb3da1f3')
    digest(other/'report.json','de6fbead0c0aeb6fc089dd20fa7e68665e6e7effbcb2bb3547da19e144fb080a')
    digest(replay/'summary.json','cc9beb2ca73403a209f02102b2e8b95c0564da64f6e3a0f519d67be39ebdf523')
    r1,r2=doc(base/'report.json'),doc(other/'report.json')
    c1,c2=doc(base/'complete.json'),doc(other/'complete.json')
    for folder,items in [(base,r1['artifacts']),(base,c1['sha256']),
                         (exp/'高阶开发评价',r1['scripts']),(other,r2['files']),
                         (other/'predictions',c2['predictions']),(exp/'低阶EMR选模对照',r2['source'])]:
        for name, expected in items.items():
            digest(folder/name,expected)
    digest(other/'protocol.json',c2['protocol_sha256'])
    proto=doc(base/'protocol.json')
    for p in [proto,doc(other/'protocol.json')]:
        require(p['split']=='standard.val' and not p['test_used'] and p['threshold']==0.5
                and p['device']=='cpu' and p['batch']==64 and p['mode']=='raw','protocol')
    digest(a/'selection.json',proto['selection_sha256'])
    digest(other/'selection.json',r2['selection'])
    pa,pe=doc(a/'selection.json'),doc(other/'selection.json')
    require(pa['release']==pe['release'] and pa['release'][:16]==version and
            not (pa['test_used'] or pe['test_used'] or pa['high_dev_used'] or pe['high_dev_used_for_selection']),
            'selection source')
    digest(a/'低阶AP6逐轮复算.csv',pa['curve_sha256'])
    digest(other/'低阶逐轮.csv',pe['curve_sha256'])
    apr=readcsv(a/'低阶AP6逐轮复算.csv')
    emr=readcsv(other/'低阶逐轮.csv')
    sr=doc(exp/'AP6选模与加载/sources.json')
    rep=doc(replay/'summary.json')
    require(rep['selection_sha256']==digest(a/'selection.json') and rep['verified']==len(rep['rows'])==18
            and rep['counts']=={'exact':9,'close':0,'review':9} and not rep['errors']
            and sum(x['n_logits'] for x in rep['rows'])==302688 and all(x['changed_at_half']==0 for x in rep['rows']),
            'AP6 replay')
    digest(exp/'AP6选模与加载/verify_selected.py',rep['replay_script_sha256'])
    require(len(apr)==len(emr)==540 and len(pa['jobs'])==len(pe['jobs'])==18,'counts')
    require({(j['arm'],j['seed']) for j in pa['jobs']}=={(g,s) for g in groups for s in seeds},'jobs')
    for ja,je in zip(pa['jobs'],pe['jobs']):
        g,s=ja['arm'],ja['seed']
        require(ja['job']==je['job']==f'seed{s}/{g}' and ja['complete_sha256']==je['complete_sha256']
                ==sr['complete_sha256'][ja['job']], 'job source')
        aa=[r for r in apr if (r['arm'],int(r['seed']))==(g,s)]
        ee=[r for r in emr if (r['组别'],int(r['种子']))==(g,s)]
        require([int(r['epoch']) for r in aa]==[int(r['轮次']) for r in ee]==list(range(1,31)), 'curve')
        scores=[float(r['ap6']) for r in aa]
        exact=[int(r['全对数']) for r in ee]
        best=next(i+1 for i,x in enumerate(scores) if max(scores)-x<=1e-8)
        require(best==ja['epoch']==je['ap_epoch'] and exact.index(max(exact))+1==je['epoch']
                and exact[best-1]==je['ap_low_exact'] and max(exact)==je['low_exact'], 'epochs')
        rr=next(r for r in rep['rows'] if (r['arm'],r['seed'])==(g,s))
        require(rr['epoch']==best and rr['weight_sha256']==ja['sha256'],'replay identity')
    for file in [a/'AP6入选清单.csv', replay/'复跑核验说明.md',replay/'逐模型差异明细.csv',
                 exp/'主实验登记.csv',exp/'study_index.json',lane/'交付/版本校验.json',
                 lane/'质检/逐组合检查.csv',lane/'质检/拼接图检查.html']:
        digest(file)
    return pa,pe


def check_exposures(plan):
    archive=lane/'交付'/plan['archive']
    digest(archive,plan['archive_sha256'])
    with zipfile.ZipFile(archive) as z:
        release=z.read('release.json')
        require(hashlib.sha256(release).hexdigest()==plan['release'],'release')
        hashes=json.loads(release)['files']
    for name in ['inputs/low.npz','inputs/aug.npz','inputs/pairs.csv','inputs/draws.csv',
                 'inputs/check.json','schedule.py','train_lane.py']:
        digest(lane/name,hashes[name])
    qa=doc(lane/'inputs/check.json')
    for i in [1,2]:
        reviews=readcsv(lane/f'质检/复核人{i}.csv')
        filled=sum(any(v.strip() for v in list(row.values())[2:]) for row in reviews)
        print('Review form',i,len(reviews),'rows with comments or judgments',filled)
    pairs=readcsv(lane/'inputs/pairs.csv')
    require(len(pairs)==5040 and len(Counter(r['target'] for r in pairs))==16
            and all(n==315 for n in Counter(r['target'] for r in pairs).values())
            and qa['sample_pairs']==68 and qa['fallback_count']==4,'pair stock')
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(lane))
    import schedule
    with np.load(lane/'inputs/aug.npz',allow_pickle=False) as z:
        aug={k:z[k] for k in ['block','fill','y']}
    with np.load(lane/'inputs/low.npz',allow_pickle=False) as z:
        orders=np.vstack([z['y'],aug['y']]).sum(1)
    draws=readcsv(lane/'inputs/draws.csv')
    require(len(draws)==540,'draws')
    for row in draws:
        arm,seed,epoch=row['arm'],int(row['seed']),int(row['epoch'])
        ids,real,_,counts=schedule.batches(arm,epoch,seed,aug)
        require(hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()==row['sha256']
                and len(ids)==16811 and counts==[int(row[k]) for k in ('real','n3','n4','filler','mix')], 'batch')
        if arm in ('C1','C2','O'):
            ref,r,_,_=schedule.batches('C3-20',epoch,seed,aug)
            require(np.array_equal(r,real),'base images')
            if arm=='O':
                require(np.array_equal(ids,ref),'O/C3-20 slots')
            else:
                changed=ids!=ref
                require(changed.sum()==(840 if arm=='C1' else 2520) and (orders[ids[changed]]==2).all()
                        and (orders[ref[changed]]==(4 if arm=='C1' else 3)).all(),'C1/C2 control')
    print('540 draws checked against the archived design')


def label(bits):
    return '+'.join(t for t,v in zip(classes,bits) if v) or '无'


def load_predictions(plans):
    with np.load(base/'index.npz',allow_pickle=False) as z:
        names=z['ids'].tolist()
        truth=z['truth'].astype(bool)
        low=z['low_truth'].astype(bool)
        lowids=z['low_ids'].tolist()
        require(z['labels'].tolist()==classes and len(set(z['matrix_sha']))==1600 and
                z['duplicate_to_kept'].shape==(100,2) and len(lowids)==2102, 'index')
    combos=Counter(label(t) for t in truth)
    require(len(combos)==16 and set(combos.values())=={100} and len(set(names+lowids))==3702
            and (truth.sum(1)==3).sum()==1200 and (truth.sum(1)==4).sum()==400,'unique development maps')
    scores={}
    for rule,folder,plan in zip(rules,[base,other/'predictions'],plans):
        for job in plan['jobs']:
            g,s=job['arm'],job['seed']
            with np.load(folder/f'{g}_{s}.npz',allow_pickle=False) as v:
                require(str(v['weight_sha256'])==job['sha256'] and int(v['epoch'])==job['epoch']
                        and str(v['arm'])==g and int(v['seed'])==s,'model')
                z=np.concatenate([v['low_logits'],v['logits']]).astype(float)
                pred=np.concatenate([v['low_pred'],v['pred']])
                require(np.isfinite(z).all() and np.array_equal(z>=0,pred),'original predictions')
                scores[rule,g,s]=(1/(1+np.exp(-z))).astype(np.float32)
    return lowids+names, np.vstack([low,truth]), scores


def analyze(plans):
    ids,y,score=load_predictions(plans)
    order=y.sum(1)
    combo=np.array([label(bits) for bits in y])
    high=sorted(set(combo[order>=3]),key=lambda k:(len(k.split('+')),k))
    ix={x:i for i,x in enumerate(ids)}
    levels={'低阶':order<3,'三阶':order==3,'四阶':order==4}
    predictions={key:z>=0.5 for key,z in score.items()}
    labels={key:[label(row) for row in p] for key,p in predictions.items()}
    checkrows=readcsv(other/'逐图对照.csv')
    require(len(checkrows)==66636,'paired count')
    seen=set()
    for row in checkrows:
        i=ix[row['样本ID']]
        g,s=row['组别'],int(row['种子'])
        seen.add((g,s,i))
        require(row['真实标签']==combo[i] and levels[row['阶数']][i],'aligned truth')
        for r in rules:
            expected=labels[r,g,s][i]
            require(row[r+'预测']==expected and int(row[r+'全对'])==int(expected==combo[i]),'paired decisions')
    require(len(seen)==66636,'unique predictions')
    threshold_rows=readcsv(other/'固定模型阈值对照.csv')
    require(len(threshold_rows)==324,'threshold rows')
    for row in threshold_rows:
        mask=levels[row['阶数']]
        yy=y[mask]
        p=score[row['选模'],row['组别'],int(row['种子'])][mask]>=np.float32(row['阈值'])
        counts=[int((yy==p).all(1).sum()),int((yy&~p).sum()),int((~yy&p).sum())]
        require(counts==[int(row[k]) for k in ['全对图数','漏报标签','误报标签']],'threshold counts')
        if row['阶数']!='低阶':
            jac=((yy&p).sum(1)/(yy|p).sum(1)).mean()
            require(abs(100*jac-float(row['高阶Jaccard(%)']))<1e-8,'Jaccard')
    per,notes=[],[]
    selected={(r,j['arm'],j['seed']):j['epoch'] for r,plan in zip(rules,plans) for j in plan['jobs']}
    for r in rules:
        for g in groups:
            for s in seeds:
                key=(r,g,s)
                p=predictions[key]
                fn=y&~p
                fp=~y&p
                correct=(p==y).all(1)
                for pattern in high:
                    mask=combo==pattern
                    per.append([r,g,s,selected[key],len(pattern.split('+')),pattern,mask.sum(),
                                correct[mask].sum(),fn[mask].sum(),fp[mask].sum(),
                                *fn[mask].sum(0),*fp[mask].sum(0)])
                if g not in ('C1','C2'):
                    continue
                for i in np.flatnonzero(order==(4 if g=='C1' else 3)):
                    m=int(fn[i].sum())
                    n=int(fp[i].sum())
                    prob=score[key][i]
                    miss=np.flatnonzero(fn[i])
                    pick=(miss[0] if m==1 and n==0 else None)
                    other_key=(r,'C3-20',s)
                    notes.append([r,g,s,selected[key],ids[i],combo[i],labels[key][i],p[i].sum(),int(correct[i]),
                        m,n,label(fn[i]),label(fp[i]),int(labels[key][i] in high and p[i].sum()==4),
                        int(combo[i] in ('C+ER+S','D+ER+S')),int(fp[i,4]),
                        (f'{prob[pick]:.10g}' if pick is not None else ''),
                        (int(1+(prob>prob[pick]).sum()) if pick is not None else ''),
                        labels[other_key][i],int(labels[other_key][i]==combo[i]),
                        *[f'{t:.10g}' for t in prob]])
    require(len(per)==576 and len(notes)==6400,'summary dimensions')
    table('16种组合逐类漏报与误报.csv',['选模','组别','种子','入选轮','阶数','组合','图数','全对图数','漏报标签总数','误报标签总数']+
          ['漏报'+s for s in classes]+['误报'+s for s in classes],per)
    table('C1与C2逐图证据.csv',['选模','组别','种子','入选轮','样本ID','真实组合','预测组合','预测标签数','全对',
          '漏报数','误报数','漏报类别','误报类别','预测为库中四阶组合','真值为C或D加ER加S','多报L',
          '只漏一种时的漏报分数','只漏一种时的漏报分数排名','同种子C3-20预测','同种子C3-20全对']+
          [f'{s}分数' for s in classes],notes)
    summary=[]
    for r in rules:
        def pred(g):
            return np.stack([predictions[r,g,s] for s in seeds])
        def exact(p):
            return (p==y).all(-1)
        def add(item,num,den,scope):
            summary.append([r,item,int(num),int(den),round(float(num)*100/den,6),scope])
        three,four=levels['三阶'],levels['四阶']
        one,two,both=pred('C1'),pred('C2'),pred('C3-20')
        for g in groups:
            pp=pred(g)
            for name,mask in levels.items():
                add(g+' '+name+'全对率',exact(pp)[:,mask].sum(),2*mask.sum(),'按预测次数')
        fn,fp=(y&~one),(~y&one)
        pure=(fn.sum(2)==1)&(fp.sum(2)==0)&four
        wrong=(~exact(one)&four)
        out3=(one.sum(2)==3)&four
        add('C1 四阶错判中预测三个标签',out3.sum(),wrong.sum(),'四阶错误')
        add('C1 四阶预测三个标签',out3.sum(),800,'全部四阶')
        add('C3-20 四阶预测三个标签',((both.sum(2)==3)&four).sum(),800,'全部四阶')
        add('C1 四阶仅漏一种',pure.sum(),800,'全部四阶')
        for k in [6,4,2]:
            add('C1 四阶仅漏'+classes[k],fn[pure][:,k].sum(),pure.sum(),'只漏一种')
        z=np.stack([score[r,'C1',s] for s in seeds])
        ii,jj,kk=np.where(fn&pure[:,:,None])
        d=z[ii,jj,kk]
        rank=1+(z[ii,jj]>d[:,None]).sum(1)
        add('C1 漏报分数排名第四',(rank==4).sum(),len(d),'四阶只漏一种，按八类分数排序')
        add('C1 漏报分数低于0.1',(d<.1).sum(),len(d),'四阶只漏一种')
        print(r,'median missing score',round(float(np.median(d)),6))
        fixed=wrong&exact(both)
        add('C1 错而 C3-20 对',fixed.sum(),800,'全部四阶')
        add('C1 对而 C3-20 错',(four&exact(one)&~exact(both)).sum(),800,'全部四阶')
        add('纠正的 C1 错误中只漏 L 或 S',(fixed&pure&(fn[:,:,4]|fn[:,:,6])).sum(),fixed.sum(),'C1 错而 C3-20 对')
        pure_extra=three&(~(y&~two).any(2))&((~y&two).any(2))
        valid4=np.array([[v in high and v.count('+')==3 for v in labels[r,'C2',s]] for s in seeds])
        add('C2 纯多报变成已知四阶组合',(pure_extra&valid4).sum(),pure_extra.sum(),'三阶只有误报')
        sub=np.isin(combo,['C+ER+S','D+ER+S'])
        for g in ['L0','C1','C2','C3-20']:
            pp=pred(g)
            add(g+' 两个组合多报 L',pp[:,sub,4].sum(),400,'C+ER+S 和 D+ER+S')
            add(g+' 两个组合全对',exact(pp)[:,sub].sum(),400,'C+ER+S 和 D+ER+S')
            add(g+' 其余十个组合全对',exact(pp)[:,three&~sub].sum(),2000,'解释用分组，主表仍含全部组合')
            add(g+' 四阶漏报中 L 与 S 所占比例',(y&~pp)[:,four][:,:,[4,6]].sum(),(y&~pp)[:,four].sum(),'全部四阶漏报标签')
        print(r,'C1',wrong.sum(),out3.sum(),pure.sum(),'C2',pure_extra.sum(),(pure_extra&valid4).sum(),
              'L extra',two[:,sub,4].sum(),'C3-20',both[:,sub,4].sum())
    table('结论分子与分母.csv',['选模','项目','分子','分母','比例(%)','统计范围'],summary)
    err=(order>=3)&y[:,2]&np.all(np.stack([(~p[:,2])&p[:,3] for p in predictions.values()]),axis=0)
    require(err.sum()==6,'edge confusion')
    table('EL与ER一致分歧.csv',['样本ID','真实组合','漏报EL且误报ER的判断数','总判断数'],
          [[ids[i],combo[i],36,36] for i in np.flatnonzero(err)])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--create',action='store_true',help='Create missing evidence files in this directory only')
    args=parser.parse_args()
    plans=validate()
    check_exposures(plans[0])
    analyze(plans)
    manifest=dict(version=version, test_used=False, base_run=base.name, alternative_run=other.name,
                  source_paths_relative_to_root=files, audit_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  output_paths_relative_to_this_folder={n:hashlib.sha256(b).hexdigest() for n,b in tables.items()})
    tables['证据校验清单.json']=json.dumps(manifest,ensure_ascii=False,sort_keys=True,indent=2).encode('utf-8')
    for name,blob in tables.items():
        path=here/name
        if not path.exists() and args.create:
            with path.open('xb') as out:
                out.write(blob)
        require(path.read_bytes()==blob,'evidence mismatch '+name)
    print('OK',len(files),'source fingerprints | 18 paired training runs | 66636 paired decisions | 324 threshold rows')


if __name__=='__main__':
    main()
