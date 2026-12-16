"""Fixed 36-model inference on authorized held-out images, without ground truth."""
import io
import json
from pathlib import Path
import sys
import time
import zipfile
from uuid import uuid4

sys.dont_write_bytecode = True
APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
import numpy as np
from inference import Engine
from protocol import (VERSION, CSV_SHA, PLAN_SHA, arrays, check, check_gpu, file_sha,
                      load_plan, now, npz, read_verified, sha, configuration)

RUN = '20261216T125217Z_387102d6'
INPUT = 'test36_images_c5f95e979118.npz'
INPUT_SHA = 'c5f95e979118ae97055abf6349a270ab5c701bd76099109e2613bc767f15c94b'
LOCAL_RECEIPT = 'cfbb079110db39e0fe1992ca25b3b662be380b90699dd7f8255892c55d10d3fb'
KIT_SHA = 'efbc8fc971b435be2c8085610928da6360054767f4fb39aa555dde595b9763ca'
DEV_BATCH = '20261216T124328Z_0e551690'
DEV_RECEIPT = '69cfff74d6ecc6f9abc32536916df5117e04729ffc1c3bacd4938f57cd8293d5'
ROWS = 3802
RESULT = 'formal36_' + RUN + '.zip'


def encode(doc):
    return (json.dumps(doc, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def put(path, data):
    digest = sha(data)
    if path.exists():
        read_verified(path, digest)
    else:
        tmp = path.with_name(path.name + '.' + uuid4().hex + '.part')
        with tmp.open('xb') as stream:
            stream.write(data)
        read_verified(tmp, digest)
        check(not path.exists(), '同一批次请勿并发执行')
        tmp.rename(path)
        read_verified(path, digest)
    return digest


def images(folder):
    data = arrays(read_verified(folder/INPUT, INPUT_SHA))
    check(set(data)=={'row','wafers'}, '输入只能包含行号与图片')
    w, row = data['wafers'], data['row']
    check(w.shape==(ROWS,52,52) and w.dtype==np.uint8 and np.isin(w,[0,1,2]).all()
          and w.any(axis=(1,2)).all() and row.dtype==np.int32
          and np.array_equal(row,np.arange(ROWS)), '输入格式或行号不符')
    return row, w


def contract(engine):
    check_gpu(engine.config)
    return dict(run=RUN, version=VERSION, split='standard.test', test_used=True, labels_loaded=False,
                input_sha256=INPUT_SHA, local_receipt=LOCAL_RECEIPT, kit_sha256=KIT_SHA,
                program_sha256=file_sha(Path(__file__)), preflight=DEV_BATCH, preflight_receipt=DEV_RECEIPT,
                plan_sha256=PLAN_SHA, selection_sha256=CSV_SHA, config=configuration(),
                rows=ROWS, order='split row zero-based', engine=engine.config)


def unpack_output(blob, job, bound):
    a = arrays(blob)
    check(set(a)=={'item_id','epoch','weight_sha256','protocol_sha256','row','logits','logits_sha256'}
          and str(a['item_id'])==job.name and int(a['epoch'])==job.epoch and
          str(a['weight_sha256'])==job.sha256 and str(a['protocol_sha256'])==bound,
          '结果与协议或权重不符 ' + job.name)
    z = a['logits']
    check(z.shape==(ROWS,8) and z.dtype==np.float32 and np.isfinite(z).all()
          and a['row'].dtype==np.int32 and np.array_equal(a['row'],np.arange(ROWS))
          and str(a['logits_sha256'])==sha(z.tobytes()), '输出行号、形状或数值不符 ' + job.name)
    return z


def bundle(out, jobs, protocol, bound):
    files = {}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf,'w') as z:
        def add(name, data):
            info = zipfile.ZipInfo(name, date_time=(2026,12,16,0,0,0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, data)
        add('protocol.json', protocol)
        for j in jobs:
            name = j.name + '.npz'
            data = (out/'predictions'/name).read_bytes()
            unpack_output(data, j, bound)
            files[name] = sha(data)
            add(name, data)
        add('files.json', encode(files))
    check(len(files)==36, '结果文件不完整')
    return put(out/RESULT, buf.getvalue())


def run(base):
    jobs, plan = load_plan()
    out = base/'formal36_gpu'/VERSION/RUN
    summary = out/'summary.json'
    if summary.exists():
        done = json.loads(summary.read_bytes())
        check(done['run']==RUN and done['finished']==36 and done['input_sha256']==INPUT_SHA
              and done['selection_sha256']==CSV_SHA and done['archive']==RESULT,
              '已有批次信息不符')
        read_verified(out/RESULT, done['archive_sha256'])
        print('FORMAL GPU FINISHED 36/36   已有完整结果，未重新执行。', out/RESULT, flush=True)
        return
    engine = Engine(plan)
    cfg = contract(engine)
    print('正式 GPU 推理', cfg['engine']['gpu'], 'float32 / batch 64', flush=True)
    row, w = images(base)
    x = engine.prepare(w)
    pred = out/'predictions'
    pred.mkdir(parents=True,exist_ok=True)
    print('输出目录', out, flush=True)
    if (out/'protocol.json').exists():
        p = (out/'protocol.json').read_bytes()
        recorded = json.loads(p)
        recorded.pop('started')
        check(cfg==recorded, '设备、环境、程序或输入与已有批次不符，已停止。禁止混用。')
    else:
        p = encode(dict(cfg,started=now()))
    bound = put(out/'protocol.json', p)
    try:
        elapsed = []
        for i, j in enumerate(jobs,1):
            path = pred/(j.name+'.npz')
            if path.exists():
                unpack_output(path.read_bytes(), j, bound)
                print(f'{i:02d}/36  {j.name}  已核对，跳过',flush=True)
                continue
            start = time.perf_counter()
            engine.load(base,j,plan)
            z = engine.forward(x)
            payload = npz(dict(item_id=j.name,epoch=j.epoch,weight_sha256=j.sha256,
                               protocol_sha256=bound,row=row,logits=z,logits_sha256=sha(z.tobytes())))
            unpack_output(payload, j, bound)
            put(path, payload)
            elapsed.append(time.perf_counter()-start)
            remaining = (36-i)*sum(elapsed)/len(elapsed)/60
            print(f'{i:02d}/36  {j.name}  已保存 {len(z):,} 条  {elapsed[-1]:.1f} 秒  '
                  f'预计剩余 {remaining:.1f} 分钟',flush=True)
        digest = bundle(out, jobs, p, bound)
        doc = dict(run=RUN, version=VERSION, test_used=True, labels_loaded=False, finished=36,
                   rows=ROWS, predictions=36*ROWS, selection_sha256=CSV_SHA, input_sha256=INPUT_SHA,
                   engine=engine.config, protocol_sha256=bound, archive=RESULT,
                   archive_sha256=digest, finished_utc=now())
        put(summary,encode(doc))
    except Exception as exc:
        put(out/('error_'+uuid4().hex+'.json'),encode(dict(time=now(),reason=repr(exc))))
        raise
    print('FORMAL GPU FINISHED 36/36  |  136,872 条预测已保存',flush=True)
    print('结果文件', out/RESULT)
    print('SHA-256', digest)
    print('测试真值只在本地。云端推理完成，待本地计分。')


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1]=='--authorized-run' and sys.argv[2]==RUN,
          '本入口只供对应的正式批次')
    run(Path('/content/drive/MyDrive/Wafer_Completion_v3'))
