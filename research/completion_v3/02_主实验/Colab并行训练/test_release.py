"""CPU verification in a temporary folder. No training on project images, no Drive writes."""
from pathlib import Path
import tempfile,sys,zipfile,csv,json,hashlib,os,importlib.util,subprocess
from concurrent.futures import ThreadPoolExecutor
K=Path(__file__).resolve().parent;release=K/'交付'
info=json.loads((release/'版本校验.json').read_text('utf8'))
arc=release/info['package']
def must(ok,what):
    if not ok:raise ValueError(what)
def main():
    must(hashlib.sha256(arc.read_bytes()).hexdigest()==info['sha256'],'zip')
    with tempfile.TemporaryDirectory(prefix='ap6test_',dir=K) as name:
        p=Path(name).resolve();code=p/'app'
        with zipfile.ZipFile(arc) as z:z.extractall(code)
        sys.path.insert(0,str(code))
        import train_lane as tr, schedule as s, numpy as np, torch
        must(tr.ROOT==code,'wrong source')
        tr.check_files(code,s.load(code/'release.json')['files'])
        d,a,checks=tr.inputs();s.audit(a,code/'inputs/budget.csv')
        rows=list(csv.DictReader((release/'任务分配.csv').open(encoding='utf-8-sig')))
        must(len(set(r['输出相对目录'] for r in rows))==len(rows)==18,'paths')
        def testlane(seed):
            doc=s.load(release/f'AP6_{seed}.ipynb')
            if importlib.util.find_spec('nbformat'):
                import nbformat
                nbformat.validate(nbformat.from_dict(doc))
            cells=[''.join(c['source']) for c in doc['cells'] if c['cell_type']=='code']
            for cell in cells:compile(cell,'notebook','exec')
            must(info['sha256'] in cells[1],'mismatched zip')
            env=dict(CODE=code,DEST=p/'runs',subprocess=subprocess,sys=sys)
            exec(cells[0],env)
            must(env['SEED']==seed and not env['PAIR_REVIEWED'],'wrong lane or QA')
            env['GROUPS']='all'
            exec(cells[2],env)
            exec(cells[3],env)
            must(not env['DEST'].exists(),'unexpected dry-run side effects')
            ensure_groups=s.lane(seed,'base')+s.lane(seed,'paired')
            must(set(ensure_groups)==set(s.lane(seed)) and len(ensure_groups)==9,'task sets')
            return [(seed,g) for g in ensure_groups]
        with ThreadPoolExecutor(2) as ex:jobs=sum(ex.map(testlane,[42,43]),[])
        must(len(set(jobs))==18,'overlap')
        print('Concurrent dry runs OK',flush=True)
        hist=K.parents[1]/'03_代码与复现/H2联合选模复验_20261216/evidence/validation.npz'
        with np.load(hist,allow_pickle=False) as h:
            result=tr.choose([dict(epoch=i+1,**tr.metrics(h['low_y'],z)) for i,z in enumerate(h['low_logits'])])
        must(result['epoch']==27,'historical AP6 check')
        must(tr.choose([dict(epoch=1,ap6=.9),dict(epoch=2,ap6=.900000006)])['epoch']==1,'tie')
        # Verify the archived optimizer and the next deterministic update on a two-feature toy system.
        f=p/'seed42/L0';cpu=torch.device('cpu');key=dict(arm='L0',seed=42)
        def toy():
            net=torch.nn.Linear(2,1)
            return net,torch.optim.AdamW(net.parameters(),lr=.001)
        def update(net,opt):
            return tr.fit_step(net,opt,torch.nn.MSELoss(),torch.tensor([[1.,2.]]),torch.tensor([[.75]]))
        with tr.claim(f) as owner:
            try:
                with tr.claim(f):raise AssertionError('duplicate ownership')
            except ValueError:pass
            m,o=toy();update(m,o)
            ep='epochs/epoch_01.pth';vp='validation/epoch_01.npz'
            files={ep:tr.save_tensor(f/ep,dict(identity=key,epoch=1,state_dict=m.state_dict())),
                   vp:tr.put(f/vp,lambda path:np.savez_compressed(path,logits=np.zeros((1,8))))}
            tr.checkpoint(f,key,m,o,[dict(epoch=1,ap6=.7)],files,cpu,owner)
            update(m,o)
            b,ob=toy();restored,_=tr.resume(f,key,b,ob,cpu);update(b,ob)
            must(len(restored)==1 and all(torch.equal(x,y) for x,y in zip(m.parameters(),b.parameters())),'resume exact')
            (f/vp).write_bytes(b'corrupt')
            try:
                tr.resume(f,key,b,ob,cpu);raise AssertionError('corrupted history accepted')
            except ValueError:pass
        # Test each input bank numerically with small tensors to avoid CUDA or training.
        raw=tr.tensors(d['w']);labels=torch.from_numpy(d['y'])
        from src.augment import reconstruct_soft_mix_sample
        for g in s.LANES[42]:
            X,Y=tr.bank(g,raw,labels,a)
            ids,_,_,counts=tr.draw(g,1,42,a,checks)
            must(X.shape[1:]==(3,52,52) and Y.shape[1]==8 and max(ids)<len(X),'bank')
            if g=='M':
                for k in [0,203,4010]:
                    i,j=a['ma'][k],a['mb'][k]
                    x,y=reconstruct_soft_mix_sample(d['w'][i],d['w'][j],d['y'][i],d['y'][j],dict(mode='mixup',lam=float(a['lam'][k])))
                    must(np.allclose(X[s.N+k].numpy(),x) and np.allclose(Y[s.N+k].numpy(),y),'mix')
            xx=tr.exposure(d,a,g,42,5)
            must(sum(r['full_real'] for r in xx)==counts[0]*30 and sum(r['full_pair_source'] for r in xx)==sum(counts[1:3])*60,'exposure')
            del X,Y
        # Forward only, on a constant synthetic input, to verify the imported architecture.
        m,loss,opt=tr.make(42,d['pos'],cpu)
        m.eval()
        with torch.inference_mode():must(m(torch.zeros(1,3,52,52)).shape==(1,8),'head')
        report=dict(release=info['run_version'],offline=True,cuda_tested=False,notebook_dry_runs=2,nonoverlapping_jobs=18,epochs_checked=540,input_banks=9,first_epoch_schedule='passed',h2_ap6_epoch=result['epoch'],toy_resume='identical',corruption='rejected',duplicate_owner='blocked on local disk',human_review='pending',formal_runs=0)
        (K/'自检结果.json').write_text(json.dumps(report,indent=2),encoding='utf8')
        print(report)
if __name__=='__main__':main()
