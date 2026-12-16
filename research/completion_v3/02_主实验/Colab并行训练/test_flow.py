"""Simulate interruption, restart and completion on a tiny artificial dataset. No project training."""
from pathlib import Path
import tempfile,zipfile,sys,json
K=Path(__file__).resolve().parent
def main():
    arcdir=K/'交付'
    release=json.loads((arcdir/'版本校验.json').read_text('utf8'))
    with tempfile.TemporaryDirectory(dir=K) as tmp:
        base=Path(tmp).resolve()
        with zipfile.ZipFile(arcdir/release['package']) as f:f.extractall(base/'code')
        sys.path.insert(0,str(base/'code'))
        import train_lane as tr, torch,numpy as np
        tr.N=8;tr.EPOCHS=3;tr.PER=1
        x=torch.arange(64).float().reshape(8,8)/64
        labels=torch.eye(8)
        d=dict(pos=np.ones(8,dtype='float32'),vy=labels.numpy(),ids=np.arange(8),val_ids=np.arange(8,16))
        def make(seed,pos,device):
            torch.manual_seed(seed);net=torch.nn.Linear(8,8)
            return net,torch.nn.BCEWithLogitsLoss(),torch.optim.AdamW(net.parameters(),lr=.01)
        tr.make=make
        tr.draw=lambda *args:(np.arange(8),None,None,[8,0,0,0,0])
        tr.exposure=lambda *args:[dict(synthetic_test=1)]
        identity=dict(seed=42,arm='L0')
        opts=(identity,d,None,None,x,labels,x,torch.device('cpu'),False)
        f=base/'toy';fn=tr.checkpoint
        def pause(*args):
            fn(*args)
            raise InterruptedError('test')
        tr.checkpoint=pause
        try:tr.train(f,*opts)
        except InterruptedError:pass
        assert not (f/'complete.json').exists() and (f/'cursor.json').is_file()
        tr.checkpoint=fn
        tr.train(f,*opts)
        result=tr.verify_done(f,identity,3)
        tr.train(base/'ref',*opts)
        assert result['ap6']==tr.verify_done(base/'ref',identity,3)['ap6']
        for j in range(1,4):
            name=f'validation/epoch_{j:02d}.npz'
            assert np.array_equal(np.load(f/name)['logits'],np.load(base/'ref'/name)['logits'])
        print('3-epoch artificial task: commit, interrupt, resume, final files, AP6 and exact prediction comparison passed.')
if __name__=='__main__':main()
