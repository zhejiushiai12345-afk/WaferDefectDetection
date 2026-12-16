"""Offline regression checks. No test data or genuine checkpoints are read."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))

from dev_guard import allowed,install
if __name__=='__main__':
    OPENED=install()

import io
import tempfile
import unittest
from unittest import mock
import numpy as np

from protocol import PRE, REPO, ROOT, TRAIN, LOW_SHA, decode, load_plan, npz, read_verified
from samples import canonical, validate_partition, wafer_hash
from statistics_eval import exact, holm, metrics, pairing, warn
import archive_io
import formal
from preflight import Archive


class Rules(unittest.TestCase):
    def test_gate_precedes_reads(self):
        with mock.patch.object(formal,'read_verified',side_effect=AssertionError('unexpected read')) as rd:
            with self.assertRaises(ValueError):
                formal.formal_inputs(None)
            rd.assert_not_called()
        with self.assertRaises(SystemExit), mock.patch('sys.stderr',io.StringIO()):
            formal.parser().parse_args([])
        for path in [REPO/'splits/standard.json',ROOT/'04_数据与模型/data/raw.npz',
                     ROOT/'04_数据与模型/data/Wafer_Map_Datasets.npz']:
            self.assertFalse(allowed(path))
        self.assertFalse(allowed(TRAIN/'inputs/low.npz',writing=True))

    def test_threshold(self):
        v=np.zeros((1,8),np.float32)
        v[0,:3]=[-.001,0,.001]
        np.testing.assert_array_equal(decode(v)[1][0,:3],[False,True,True])
        v[0,1]=np.nan
        with self.assertRaises(ValueError):
            decode(v)

    def test_low_warning(self):
        self.assertFalse(warn(-2,100))
        self.assertTrue(warn(-3,100))
        self.assertFalse(warn(-42,2102))
        self.assertTrue(warn(-43,2102))
        self.assertFalse(warn(0,2102))

    def test_exact_holm(self):
        self.assertEqual(exact(0,0),1)
        self.assertEqual(exact(5,0),0.0625)
        self.assertEqual(exact(1,7),exact(7,1))
        np.testing.assert_allclose(holm([.06,.005,.03,.015]),[.06,.02,.06,.045])
        np.testing.assert_allclose(holm([1,.1,.1,.1]),[1,.4,.4,.4])
        with self.assertRaises(ValueError):
            holm([.1,float('nan')])

    def test_directions(self):
        a=np.array([True,False,True,True,False])
        b=np.array([True,False,False,False,True])
        self.assertEqual(pairing(a,b),[1,1,2,1,1,20])
        self.assertEqual(pairing(b,a),[1,1,1,2,-1,-20])
        self.assertEqual(pairing(a,a)[2:4],[0,0])

    def test_multi_label(self):
        a=np.array([[1,1,1,1,0,0,0,0]],dtype=bool)
        b=np.array([[1,1,1,0,0,0,0,0]],dtype=bool)
        self.assertEqual(metrics(a,b,True),[1,0,0,75,100,0])
        c=np.array([[1,1,0,0,1,0,0,0]],dtype=bool)
        self.assertEqual(metrics(a,c,True),[1,0,0,40,200,100])
        self.assertEqual(metrics(a,a,False)[3:],[None]*3)

    def test_dedup(self):
        ids=['b','a','c']
        hashes=['a','a','c']
        np.testing.assert_array_equal(canonical(ids,hashes,[1,1,0]),[1,1,2])
        with self.assertRaisesRegex(ValueError,'同图异标'):
            canonical(ids,hashes,[1,0,0])
        with self.assertRaisesRegex(ValueError,'异矩阵'):
            canonical(ids,hashes,[1,1,0],[1,2,3])
        with self.assertRaises(ValueError):
            canonical(['a','a'],['a','b'],[0,0])

    def test_partition(self):
        parts=dict(train_ids=['b'],val_ids=['c'],test_ids=['d','a'])
        np.testing.assert_array_equal(validate_partition(parts,list('abcd'),list('0123')),[3,0])
        with self.assertRaises(ValueError):
            validate_partition(parts,list('abcd'),list('0121'))
        with self.assertRaises(ValueError):
            validate_partition(dict(parts,test_ids=['c','a']),list('abcd'),list('0123'))


    def test_gpu_protocol(self):
        from inference import gpu_runtime
        from protocol import check_gpu
        import torch
        # Simulate the CUDA control API, never allocate a GPU tensor in offline checks.
        stub=mock.Mock()
        stub.cuda.is_available.return_value=True
        stub.cuda.get_device_name.return_value='NVIDIA L4'
        stub.device=torch.device
        stub.backends.cudnn.version.return_value=91000
        stub.version.cuda='13.0'
        stub.is_autocast_enabled.return_value=False
        device,hardware=gpu_runtime(stub)
        cfg=dict(device=str(device),torch='2',torchvision='0.3',dtype='float32',batch=64,
                 memory_format='channels_last',model='resnet18',**hardware)
        check_gpu(cfg)
        for key,value in [('device','cpu'),('dtype','float16'),('cudnn_tf32',True),('amp',True),
                          ('batch',128),('gpu',''),('cudnn_benchmark',True),('matmul_tf32',True)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_gpu(dict(cfg,**{key:value}))
        stub.is_autocast_enabled.return_value=True
        with self.assertRaisesRegex(ValueError,'混合精度'):
            gpu_runtime(stub)

    def test_no_cuda_no_execution(self):
        import torch
        with mock.patch.object(torch.cuda,'is_available',return_value=False), \
             mock.patch.object(formal,'formal_inputs') as read, mock.patch.object(formal,'new_run') as new, \
             mock.patch.object(formal.Engine,'verify_weights') as weights, \
             mock.patch.object(sys,'argv',['formal.py','--weights-only','--weights-root',str(PRE)]):
            with self.assertRaisesRegex(ValueError,'CUDA GPU'):
                formal.main()
            read.assert_not_called()
            new.assert_not_called()
            weights.assert_not_called()


def fixture_engine(plan):
    # A local fixture with random parameters, no CPU option in the production CLI.
    import torch
    with mock.patch('inference.gpu_runtime',return_value=(torch.device('cpu'),{})):
        return formal.Engine(plan)


class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        PRE.mkdir(parents=True,exist_ok=True)
        cls.jobs,cls.plan=load_plan()
        cls.archive=Archive()
        cls.idx=cls.archive.index()

    def test_assembly_from_synthetic_bytes(self):
        # Emulate the container and its dimensions in RAM, never read a dataset or split file.
        # Reuse only development labels. Generate a distinct artificial bit pattern per matrix.
        ids=np.array([f'wm_{i:05d}' for i in range(38015)])
        tail=np.arange(3802)
        tail[3702:]=self.idx.rep[3702:]
        wafer=np.zeros((38015,52,52),dtype=np.uint8)
        wafer[-3802:,1,0:12]=((tail[:,None] >> np.arange(12)) & 1)+1
        y=np.zeros((38015,8),np.uint8)
        y[-3802:]=self.idx.truth
        h=np.array([str(i).zfill(64) for i in range(38015)])
        h[-3802:]=[wafer_hash(w) for w in wafer[-3802:]]
        doc=dict(train_ids=ids[:30411].tolist(),val_ids=ids[30411:-3802].tolist(),
                 test_ids=ids[-3802:].tolist()[::-1])
        blob=npz(dict(sample_ids=ids,wafers=wafer,y=y,matrix_hashes=h))
        idx,x=formal.unpack(blob,doc)
        self.assertTrue(not idx.development and idx.main.sum()==3702)
        self.assertEqual(x.shape,(3802,52,52))
        self.assertEqual(idx.ids.tolist(),doc['test_ids'])
        self.assertFalse(idx.main[:100].any())
        p=idx.truth.copy()
        p[0,1]=~p[0,1]
        with self.assertRaises(ValueError):
            idx.validate_pred(p)

    def test_resume_and_tamper(self):
        PRE.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=PRE,prefix='fixture-') as tmp:
            path=Path(tmp)
            self.assertEqual(path.resolve().parent,PRE.resolve())
            (path/'predictions').mkdir()
            archive_io.initialize(path,True,dict(fixture=True))
            archive_io.save_index(path,self.idx)
            with self.assertRaises(ValueError):
                archive_io.initialize(path,True,dict(fixture=False))
            j=self.jobs[0]
            op=mock.Mock(return_value=self.archive.logits(j))
            self.assertEqual(archive_io.put_item(path,self.idx,j,op),'ok')
            self.assertEqual(archive_io.put_item(path,self.idx,j,op),'verified')
            op.assert_called_once()
            with self.assertRaises(FileNotFoundError):
                archive_io.recompute(path,True)
            item=path/'predictions'/(j.name+'.npz')
            with item.open('ab') as f:
                f.write(b'corruption')
            with self.assertRaisesRegex(ValueError,'SHA-256'):
                archive_io.put_item(path,self.idx,j,op)
            op.assert_called_once()

    def test_gpu_resume_and_environment(self):
        cfg=dict(device='cuda:0',gpu='NVIDIA L4',cuda='13.0',cudnn=91000,torch='2',torchvision='0.3',
                 dtype='float32',batch=64,memory_format='channels_last',model='resnet18',
                 matmul_tf32=False,cudnn_tf32=False,amp=False,cudnn_deterministic=True,cudnn_benchmark=False)
        with tempfile.TemporaryDirectory(dir=PRE,prefix='device-check-') as tmp:
            path=Path(tmp)
            self.assertEqual(path.resolve().parent,PRE.resolve())
            with self.assertRaisesRegex(ValueError,'CUDA'):
                archive_io.initialize(path,False,dict(engine=dict(cfg,device='cpu')))
            self.assertFalse((path/'protocol.json').exists())
            archive_io.initialize(path,False,dict(engine=cfg))
            archive_io.initialize(path,False,dict(engine=cfg))
            for change in [dict(gpu='Tesla T4'),dict(cuda='12.8'),dict(cudnn=91100)]:
                with self.assertRaisesRegex(ValueError,'跨版本'):
                    archive_io.initialize(path,False,dict(engine=dict(cfg,**change)))

    def test_archive_prediction_identity(self):
        j=self.jobs[0]
        data=archive_io.pack(self.idx,j,self.archive.logits(j))
        self.assertEqual(data['high_jaccard'].shape,(1700,))
        self.assertEqual(data['scores'].shape,(3802,8))
        with tempfile.TemporaryDirectory(dir=PRE,prefix='identity-') as tmp:
            path=Path(tmp)
            self.assertEqual(path.resolve().parent,PRE.resolve())
            (path/'predictions').mkdir()
            archive_io.initialize(path,True,dict(fixture=True))
            archive_io.save_index(path,self.idx)
            from protocol import dump,sha
            data['ids']=data['ids'][::-1]
            blob=npz(data)
            (path/'predictions'/(j.name+'.npz')).write_bytes(blob)
            dump(path/'predictions'/(j.name+'.json'),dict(
                identity=archive_io.identity(path,j),sha256=sha(blob)))
            with self.assertRaisesRegex(ValueError,'行序'):
                archive_io.load_item(path,self.idx,j)

    def test_cpu_model_and_checkpoint_format(self):
        # A seeded in-memory network tests tensor plumbing only. Its output is never scored.
        import torch
        torch.manual_seed(0)
        engine=fixture_engine(self.plan)
        with np.load(io.BytesIO(read_verified(TRAIN/'inputs/low.npz',LOW_SHA)),allow_pickle=False) as data:
            x=engine.prepare(data['vw'][:65])
        from protocol import check_gpu
        with self.assertRaises(ValueError):
            check_gpu(engine.config)
        with self.assertRaisesRegex(ValueError,'float32'):
            engine.forward(x.double())
        with mock.patch.object(engine,'device',torch.device('cuda:0')):
            with self.assertRaisesRegex(ValueError,'模型'):
                engine.forward(x)
        before=engine.forward(x)
        self.assertEqual(before.shape,(65,8))
        with mock.patch.object(engine,'load') as load, mock.patch('sys.stdout',io.StringIO()) as log:
            engine.verify_weights(PRE,self.jobs,self.plan)
            self.assertEqual(load.call_count,36)
            self.assertIn('64 + 1',log.getvalue())
        cfg={'fixture':True}
        out=io.BytesIO()
        torch.save(dict(identity=cfg,epoch=2,step=264,state_dict=engine.model.state_dict()),out)
        engine.load_selected(engine.model,out.getvalue(),cfg,2)
        np.testing.assert_array_equal(before,engine.forward(x))
        with self.assertRaises(ValueError):
            engine.load_selected(engine.model,out.getvalue(),cfg,3)
        self.assertFalse(torch.cuda.is_initialized())

    def test_alternate_selection_is_not_the_ap6_epoch(self):
        # Exercise the real loader path with a temporary checkpoint, never use the cloud.
        import json,torch
        from protocol import LABELS,sha
        from dataclasses import replace
        engine=fixture_engine(self.plan)
        j=next(v for v in self.jobs if v.rule=='EMR')
        ap=next(v for v in self.jobs if (v.rule,v.arm,v.seed)==('AP6',j.arm,j.seed))
        cfg=dict(release=self.plan['release'],arm=j.arm,seed=j.seed,classes=LABELS,epochs=30,
                 model='resnet18',selection='low_AP6',test_used=False,high_dev_used=False)
        out=io.BytesIO()
        torch.save(dict(identity=cfg,epoch=j.epoch,step=132*j.epoch,state_dict=engine.model.state_dict()),out)
        checkpoint=out.getvalue()
        complete=json.dumps(dict(identity=cfg,files={f'epochs/epoch_{j.epoch:02d}.pth':sha(checkpoint)},
                                 best=dict(epoch=ap.epoch),rows=[{}]*30)).encode()
        j=replace(j,complete_sha256=sha(complete),sha256=sha(checkpoint))
        with tempfile.TemporaryDirectory(dir=PRE,prefix='load-') as tmp:
            path=Path(tmp)
            self.assertEqual(path.resolve().parent,PRE.resolve())
            dest=path/j.weight
            dest.parent.mkdir(parents=True)
            (dest.parents[1]/'complete.json').write_bytes(complete)
            dest.write_bytes(checkpoint)
            engine.load(path,j,self.plan)
            with dest.open('ab') as f:
                f.write(b'tamper')
            with self.assertRaisesRegex(ValueError,'SHA-256'):
                engine.load(path,j,self.plan)


if __name__=='__main__':
    unittest.main(verbosity=2)
