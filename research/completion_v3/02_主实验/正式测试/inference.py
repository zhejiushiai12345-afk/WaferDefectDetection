"""GPU evaluation with the same network, input encoding and validated loader as training."""
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from protocol import (LABELS, REPLAY, REPO, REPLAY_SHA, TRAIN, VERSION, check, decode,
                      file_sha, read_verified, sha)


def validate_sources(plan):
    archive=TRAIN/'交付'/plan['archive']
    with ZipFile(io.BytesIO(read_verified(archive,plan['archive_sha256']))) as z:
        release=z.read('release.json')
        check(sha(release)==plan['release'],'训练源码版本')
        src={k:v for k,v in json.loads(release)['files'].items() if k.startswith('src/')}
    check(len(src)==8,'训练源码数量')
    for name,digest in src.items():
        check(file_sha(REPO/name)==digest,'训练共用源码变化 '+name)
    check(file_sha(REPLAY/'verify_selected.py')==REPLAY_SHA,'权重加载代码变化')
    return src


def gpu_runtime(torch):
    """Match the 36-model low-order Colab replay. Never fall back to CPU."""
    check(torch.cuda.is_available(), '没有可用的 CUDA GPU，已停止。请在 Colab 连接 GPU 运行时。')
    device=torch.device('cuda:0')
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    check(not torch.is_autocast_enabled(), '请关闭混合精度')
    return device, dict(gpu=torch.cuda.get_device_name(device),cuda=torch.version.cuda,
                        cudnn=torch.backends.cudnn.version(),
                        cudnn_deterministic=torch.backends.cudnn.deterministic,
                        cudnn_benchmark=torch.backends.cudnn.benchmark,
                        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                        cudnn_tf32=torch.backends.cudnn.allow_tf32,amp=False)


class Engine:
    def __init__(self,plan):
        import torch
        self.device,hardware=gpu_runtime(torch)
        sources=validate_sources(plan)
        sys.path[:0]=[str(REPO),str(REPLAY)]
        import torchvision
        from src import LABEL_ORDER
        from src.dataset import encode
        from src.evaluate import decode_predictions
        from src.model import build_model
        import verify_selected
        check(list(LABEL_ORDER)==LABELS and Path(verify_selected.__file__).resolve()==REPLAY/'verify_selected.py',
              '网络标签或加载模块路径错误')
        for name in sources:
            mod='src' if name=='src/__init__.py' else name[:-3].replace('/','.')
            if mod in sys.modules:
                check(Path(sys.modules[mod].__file__).resolve()==REPO/name,'导入位置错误 '+mod)
        torch.set_num_threads(min(8,torch.get_num_threads()))
        self.torch=torch
        self.encode=encode
        self.original_decoder=decode_predictions
        self.load_selected=verify_selected.load_selected
        self.model=build_model('resnet18').to(device=self.device,dtype=torch.float32,
                                             memory_format=torch.channels_last).eval()
        self.config=dict(torch=str(torch.__version__),torchvision=str(torchvision.__version__),
                         device=str(self.device),threads=torch.get_num_threads(),dtype='float32',
                         batch=64,memory_format='channels_last',model='resnet18',
                         source_sha256=sources,loader_sha256=REPLAY_SHA,**hardware)

    def prepare(self,wafers):
        array=np.stack([self.encode(w) for w in wafers])
        check(array.shape==(len(wafers),3,52,52) and array.dtype==np.float32,'编码形状错误')
        return self.torch.from_numpy(array).to(device=self.device,memory_format=self.torch.channels_last)

    def forward(self,x):
        param=next(self.model.parameters())
        check(x.device==param.device==self.device and x.dtype==param.dtype==self.torch.float32
              and not self.model.training and not self.torch.is_autocast_enabled(),
              '模型、输入、推理模式或 float32 精度不符')
        with self.torch.inference_mode():
            result=self.torch.cat([self.model(chunk) for chunk in x.split(self.config['batch'])])
            check(result.device==self.device and result.dtype==self.torch.float32,
                  '输出设备或精度不符')
            z=result.cpu().numpy()
        check(z.shape==(len(x),8) and np.array_equal(self.original_decoder(z,mode='raw'),decode(z)[1]),
              '输出形状或 raw 判定变化')
        return z

    def load(self,weights_root,j,plan):
        path=weights_root/j.weight
        doc=json.loads(read_verified(path.parents[1]/'complete.json',j.complete_sha256))
        cfg=doc['identity']
        ap_choice=next(d for d in plan['jobs'] if (d['arm'],d['seed'])==(j.arm,j.seed))
        check(cfg['release']==plan['release'] and cfg['release'][:16]==VERSION and
              (cfg['arm'],cfg['seed'])==(j.arm,j.seed) and cfg['classes']==LABELS and
              cfg['model']=='resnet18' and cfg['epochs']==len(doc['rows'])==30 and
              cfg['selection']=='low_AP6' and cfg['test_used'] is False and cfg['high_dev_used'] is False
              and doc['best']['epoch']==ap_choice['epoch'] and
              doc['files'][f'epochs/epoch_{j.epoch:02d}.pth']==j.sha256,'训练完成记录不符 '+j.name)
        self.load_selected(self.model,read_verified(path,j.sha256),cfg,j.epoch)
        check(all(p.device==self.device for p in self.model.parameters()) and
              all(b.device==self.device for b in self.model.buffers()), '权重设备不一致 '+j.name)

    def verify_weights(self,root,jobs,plan):
        # A missing or malformed last checkpoint must fail before opening the held-out data.
        for i,j in enumerate(jobs,1):
            self.load(root,j,plan)
            print(f'CHECK {i}/36 {j.name}',flush=True)
        # A complete batch and a tail on an artificial input exercise the GPU kernels.
        # This runs before any access to the corpus and produces no scores or saved predictions.
        sample=np.ones((65,52,52),dtype=np.uint8)
        sample[:,26,26]=2
        output=self.forward(self.prepare(sample))
        check(output.shape==(65,8),'GPU 推理自检失败')
        print('GPU 推理自检通过，64 + 1 条人工输入',flush=True)
