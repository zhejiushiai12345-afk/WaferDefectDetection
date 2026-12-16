"""One Colab GPU, one independent seed lane. No calls to other runtimes or test splits."""
import os, sys, argparse, random, hashlib, time, csv, json, uuid, tempfile, platform
from pathlib import Path
from datetime import datetime,timezone
from contextlib import contextmanager
import numpy as np
import torch, torchvision, sklearn
from sklearn.metrics import average_precision_score
from schedule import (ROOT,DATA,N,EPOCHS,PER,LANES,BASIC,ensure,load,sha,lane,read_npz,batches,choose)
from src import LABEL_ORDER
from src.paths import atomic_copy
from src.dataset import encode
from src.losses import build_loss,compute_pos_weight
from src.model import build_model
from src.evaluate import compute_macro_ap
def now():return datetime.now(timezone.utc).isoformat()
def put(dst,fn):
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td)/dst.name; fn(tmp);atomic_copy(tmp,dst)
        return sha(tmp)
def write_json(dst,d):
    return put(dst,lambda p:p.write_text(json.dumps(d,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8'))
def save_tensor(dst,d):return put(dst,lambda p:torch.save(d,p))
def save_csv(dst,items):
    def dump(p):
        with p.open('w',newline='',encoding='utf-8-sig') as h:
            w=csv.DictWriter(h,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
    return put(dst,dump)
def metrics(y,z):
    ensure(y.shape==z.shape and y.shape[1]==8 and np.isfinite(z).all() and y.sum(1).max()<=2,'AP inputs')
    active=['C','D','EL','ER','L','S']
    sel=[LABEL_ORDER.index(k) for k in active]
    ap=average_precision_score(y[:,sel],z[:,sel],average=None)
    yy=y.copy();yy[:,[5,7]]=0
    value,n=compute_macro_ap(yy,z)
    ensure(n==6 and abs(value-float(ap.mean()))<1e-10,'AP calculation disagrees')
    return dict(ap6=float(value),**{'ap_'+k:float(v) for k,v in zip(active,ap)})
def configure(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
@contextmanager
def claim(folder,allow_interrupted=False):
    # The two distributed notebooks never share a task directory. This guard catches accidental re-entry.
    folder.mkdir(parents=True,exist_ok=True)
    busy=folder/'running.json';token=uuid.uuid4().hex
    if busy.exists():
        ensure(allow_interrupted,'Existing task owner. Check the original session before enabling resume after interruption.')
        busy.rename(folder/('interrupted_'+token+'.json'))
    with busy.open('x',encoding='utf8') as f:json.dump(dict(token=token,started=now()),f)
    def assert_owner():ensure(load(busy)['token']==token,'Task ownership changed')
    try:
        assert_owner();yield assert_owner
    finally:
        if busy.exists() and load(busy).get('token')==token:busy.unlink()
def inputs():
    d=read_npz('low.npz');a=read_npz('aug.npz')
    ensure(len(d['ids'])==N and len(d['val_ids'])==2102 and set(d['ids']).isdisjoint(d['val_ids']),'partition')
    ensure(d['y'].sum(1).max()==2 and d['vy'].sum(1).max()==2,'low only')
    ensure(np.array_equal(compute_pos_weight(d['y']),d['pos']),'weight drift')
    ensure(a['y'].shape==(5040,8) and (a['y'].sum(1)==4).sum()==1260,'pool shape')
    ensure(np.array_equal(d['y'][a['host']]+d['y'][a['donor']],a['y']),'target mismatch')
    with (DATA/'draws.csv').open(encoding='utf-8-sig',newline='') as f:
        checks={(r['arm'],int(r['seed']),int(r['epoch'])):r['sha256'] for r in csv.DictReader(f)}
    ensure(len(checks)==540,'draw manifest')
    return d,a,checks
def draw(g,e,s,a,checks):
    ids,real,slots,counts=batches(g,e,s,a)
    ensure(hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()==checks[g,s,e],(g,s,e))
    return ids,real,slots,counts
def tensors(w):
    return torch.from_numpy(np.stack([encode(q) for q in w]))
def bank(g,raw,labels,a):
    if g in ('C0','L0'):return raw,labels
    if g=='M':
        i,j=a['ma'],a['mb'];f=torch.from_numpy(a['lam'][:,None])
        lam=f[:,:,None,None]
        aux=lam*raw[i]+(1-lam)*raw[j];y=f*labels[i]+(1-f)*labels[j]
    else:
        aux=tensors(a['union' if g=='O' else 'local']);y=torch.from_numpy(a['y'])
    return torch.cat([raw,aux]),torch.cat([labels,y])
def fit_step(net,opt,fn,xb,yb):
    opt.zero_grad(set_to_none=True);loss=fn(net(xb),yb)
    if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
    loss.backward();opt.step()
    return float(loss.detach().item())
def make(seed,weights,device):
    configure(seed)
    model=build_model('resnet18').to(device)
    loss=build_loss('weighted_bce',pos_weight=weights).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    return model,loss,opt
def probe(d,device):
    # Disposable benchmark, initialization is reset for each formal job.
    net,fn,opt=make(99001,d['pos'],device)
    x=tensors(d['w'][:128]).to(device);y=torch.from_numpy(d['y'][:128]).to(device)
    net.train();torch.cuda.reset_peak_memory_stats()
    for _ in range(3):fit_step(net,opt,fn,x,y)
    torch.cuda.synchronize();start=time.monotonic()
    for _ in range(20):fit_step(net,opt,fn,x,y)
    torch.cuda.synchronize()
    return dict(probe=True,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
        peak_MiB=torch.cuda.max_memory_allocated()/1024**2,steps_per_second=20/(time.monotonic()-start),at=now())
def check_files(folder,files):
    for key,h in files.items():
        path=folder/key
        ensure(path.resolve().is_relative_to(folder.resolve()) and path.is_file() and sha(path)==h,'Missing or changed '+key)
def verify_done(folder,identity,epochs=EPOCHS):
    doc=load(folder/'complete.json')
    ensure(doc['identity']==identity and len(doc['rows'])==epochs and doc['best']==choose(doc['rows']),'Result identity/selection')
    required={'train_log.csv','chosen.json','exposure.csv','val_index.npz'}
    for e in range(1,epochs+1):required.update([f'epochs/epoch_{e:02d}.pth',f'validation/epoch_{e:02d}.npz'])
    ensure(set(doc['files'])==required,'Result manifest')
    check_files(folder,doc['files'])
    ensure(load(folder/'chosen.json')['epoch']==doc['best']['epoch'],'Wrong selection')
    return doc['best']
def checkpoint(folder,identity,net,opt,history,files,device,owner):
    e=len(history);owner()
    old=load(folder/'cursor.json') if (folder/'cursor.json').exists() else {}
    other='resume_b.pt' if old.get('resume')=='resume_a.pt' else 'resume_a.pt'
    state=dict(identity=identity,epoch=e,optimizer=opt.state_dict(),cpu=torch.get_rng_state(),
         gpu=torch.cuda.get_rng_state() if device.type=='cuda' else None)
    h=save_tensor(folder/other,state)
    owner()
    write_json(folder/'cursor.json',dict(identity=identity,rows=history,files=files,resume=other,resume_sha256=h))
    # Only the prior temporary optimizer cache is recycled. Epoch weights stay immutable.
    if old.get('resume') in ('resume_a.pt','resume_b.pt'):
        (folder/old['resume']).unlink(missing_ok=True)
def resume(folder,identity,net,opt,device):
    path=folder/'cursor.json'
    if not path.exists():return [],{}
    doc=load(path);rows=doc['rows'];files=doc['files'];e=len(rows)
    ensure(identity==doc['identity'] and 1<=e<=EPOCHS and doc['resume'] in ('resume_a.pt','resume_b.pt'),'Wrong resume identity')
    choose(rows)
    need=set()
    for i in range(1,e+1):need.update([f'epochs/epoch_{i:02d}.pth',f'validation/epoch_{i:02d}.npz'])
    ensure(set(files)==need,'Partial checkpoint')
    check_files(folder,{**files,doc['resume']:doc['resume_sha256']})
    info=torch.load(folder/doc['resume'],map_location='cpu',weights_only=True)
    ck=torch.load(folder/f'epochs/epoch_{e:02d}.pth',map_location='cpu',weights_only=True)
    ensure(info['identity']==ck['identity']==identity and ck['epoch']==info['epoch']==e,'Resume mismatch')
    net.load_state_dict(ck['state_dict'],strict=True);opt.load_state_dict(info['optimizer'])
    torch.set_rng_state(info['cpu'])
    if device.type=='cuda':torch.cuda.set_rng_state(info['gpu'])
    return rows,files
def exposure(d,a,g,seed,best):
    totals=np.zeros((len(d['ids']),4),np.int32);snap=None
    for e in range(1,EPOCHS+1):
        ids,real,slots,_=batches(g,e,seed,a);totals[real,0]+=1
        if g=='M':
            for key in ('ma','mb'):np.add.at(totals[:,3],a[key][slots],1)
        else:
            orders=a['y'][slots].sum(1)
            fill=(orders=={'C1':4,'C2':3}.get(g,0))|(g=='C0')
            np.add.at(totals[:,1],a['fill'][slots[fill]],1)
            for key in ('host','donor'):np.add.at(totals[:,2],a[key][slots[~fill]],1)
        if e==best:snap=totals.copy()
    labels=['real','repeat','pair_source','mix_source']
    return [dict(id=str(sid),**{pre+name:int(values[i,j]) for pre,values in [('selected_',snap),('full_',totals)] for j,name in enumerate(labels)}) for i,sid in enumerate(d['ids'])]
def train(folder,identity,d,a,checks,raw,y,val,device,restart):
    g=identity['arm'];seed=identity['seed']
    with claim(folder,restart) as owner:
        if (folder/'complete.json').is_file():
            print('Verified and skipped',g,seed,verify_done(folder,identity)['epoch']);return
        marker=folder/'config.json'
        if marker.exists():ensure(load(marker)==identity,'Conflicting job')
        else:
            ensure(not [f for f in folder.iterdir() if f.name!='running.json' and not f.name.startswith('interrupted_')],'Unexpected files')
            write_json(marker,identity)
        net,loss,opt=make(seed,d['pos'],device)
        rows,files=resume(folder,identity,net,opt,device)
        x,t=bank(g,raw,y,a);x=x.to(device);t=t.to(device)
        print(g,seed,'resuming at epoch',len(rows)+1,flush=True)
        for e in range(len(rows)+1,EPOCHS+1):
            owner();start=time.monotonic();net.train()
            ids,_,_,counts=draw(g,e,seed,a,checks);steps=0;total=0.
            indexes=torch.as_tensor(ids,dtype=torch.long,device=device)
            for ix in indexes.split(128):
                total+=fit_step(net,opt,loss,x.index_select(0,ix),t.index_select(0,ix))*len(ix);steps+=1
            ensure(steps==PER and len(indexes)==N,'budget')
            epoch_name=f'epochs/epoch_{e:02d}.pth';pred_name=f'validation/epoch_{e:02d}.npz'
            owner()
            files[epoch_name]=save_tensor(folder/epoch_name,dict(identity=identity,epoch=e,step=e*PER,state_dict=net.state_dict()))
            net.eval()
            with torch.inference_mode():
                logits=torch.cat([net(chunk) for chunk in val.split(256)]).cpu().numpy()
            result=metrics(d['vy'],logits)
            files[pred_name]=put(folder/pred_name,lambda p:np.savez_compressed(p,epoch=e,logits=logits))
            r=dict(epoch=e,steps=e*PER,loss=total/N,**result,real=counts[0],s3=counts[1],s4=counts[2],repeat=counts[3],mix=counts[4],
                gpu=torch.cuda.get_device_name() if device.type=='cuda' else 'cpu',torch=str(torch.__version__),torchvision=str(torchvision.__version__),
                numpy=np.__version__,sklearn=sklearn.__version__,python=platform.python_version(),seconds=time.monotonic()-start,finished_utc=now())
            r.update({'sum_'+k:float(f) for k,f in zip(LABEL_ORDER,t.index_select(0,indexes).double().sum(0).cpu().tolist())})
            rows.append(r)
            save_csv(folder/'train_log.csv',rows)
            # Keep a recoverable optimizer state every epoch. No race on shared summaries.
            checkpoint(folder,identity,net,opt,rows,files,device,owner)
            print(f"{g} {seed} {e:02d}/30 AP6 {r['ap6']:.7f} loss {total/N:.5f}",flush=True)
        owner();best=choose(rows);ep=best['epoch'];key=f'epochs/epoch_{ep:02d}.pth'
        files['train_log.csv']=save_csv(folder/'train_log.csv',rows)
        files['val_index.npz']=put(folder/'val_index.npz',lambda p:np.savez_compressed(p,ids=d['val_ids'],truth=d['vy'],labels=LABEL_ORDER))
        files['chosen.json']=write_json(folder/'chosen.json',dict(epoch=ep,ap6=best['ap6'],path=key,sha256=files[key],test_used=False))
        files['exposure.csv']=save_csv(folder/'exposure.csv',exposure(d,a,g,seed,ep))
        owner()
        check_files(folder,files)
        write_json(folder/'complete.json',dict(identity=identity,rows=rows,best=best,files=files,finished=now()))
        for tmp in ['resume_a.pt','resume_b.pt','cursor.json']:
            (folder/tmp).unlink(missing_ok=True)
        print('COMPLETE',g,seed,ep,best['ap6'],flush=True)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,required=True,choices=list(LANES))
    ap.add_argument('--groups',default='base');ap.add_argument('--output',type=Path)
    ap.add_argument('--reviewed',action='store_true');ap.add_argument('--recover-interrupted',action='store_true')
    ap.add_argument('--execute',action='store_true');args=ap.parse_args()
    selected=lane(args.seed,args.groups)
    manifest=load(ROOT/'release.json')
    check_files(ROOT,manifest['files'])
    version=sha(ROOT/'release.json')
    d,a,checks=inputs()
    for g in selected:
        for e in range(1,EPOCHS+1):draw(g,e,args.seed,a,checks)
    print('Validated',version[:16],args.seed,selected,flush=True)
    if not args.execute:return
    ensure(args.reviewed or all(g in BASIC for g in selected),'First finish the paired image check. Use base to run L0, M, C0 independently.')
    ensure(torch.cuda.is_available() and args.output and args.output.is_dir(),'Choose a CUDA runtime and mounted output directory')
    root=args.output/version[:16]/f'seed{args.seed}';device=torch.device('cuda')
    ensure(not root.resolve().is_relative_to(ROOT.resolve()),'Do not write into the inputs')
    # Each runtime has its own probe, local cached input tensors and its own seed tree.
    opts=dict(release=version,seed=args.seed,model='resnet18',epochs=EPOCHS,learning_rate=.001,weight_decay=.0001,
        loss='weighted_bce',pos_weight=d['pos'].tolist(),batch=128,steps=PER,classes=list(LABEL_ORDER),
        selection='low_AP6',tie=1e-8,test_used=False,high_dev_used=False)
    todo=[]
    for g in selected:
        identity=dict(opts,arm=g)
        if (root/g/'complete.json').exists():
            print('Verified completed job',g,verify_done(root/g,identity)['epoch'],flush=True)
        else:todo.append(g)
    if not todo:return
    benchmark=probe(d,device)
    print('Probe',benchmark,flush=True)
    write_json(root/'probes'/(uuid.uuid4().hex+'.json'),benchmark)
    raw=tensors(d['w']);val=tensors(d['vw']).to(device);labels=torch.from_numpy(d['y'])
    for g in todo:
        train(root/g,dict(opts,arm=g),d,a,checks,raw,labels,val,device,args.recover_interrupted)
        torch.cuda.empty_cache()
if __name__=='__main__':main()
