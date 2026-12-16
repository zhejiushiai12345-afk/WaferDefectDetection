"""Formal GPU entry point. No default action, no automatic network retrieval or selection."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))

import argparse
import io
import json
import numpy as np

from protocol import (ROOT, REPO, VERSION, RAW_SHA, SPLIT_SHA, check, check_gpu, file_sha, load_plan,
                      read_verified)
from samples import Index, canonical, validate_partition, wafer_hash
from archive_io import (batch_path, finish, initialize, new_run, put_item, recompute,
                        record_errors, save_index, verify_batch)
from inference import Engine


def formal_inputs(permission):
    """Only reached after authorization and validation of all 36 checkpoint files."""
    check(permission==VERSION,'测试集保持封存')
    raw=ROOT/'04_数据与模型/data/raw.npz'
    split=REPO/'splits/standard.json'
    return unpack(read_verified(raw,RAW_SHA),json.loads(read_verified(split,SPLIT_SHA)))


def unpack(blob,split):
    """Validate a verified canonical input, order by split IDs, never drop repeated inputs."""
    with np.load(io.BytesIO(blob),allow_pickle=False) as f:
        ids=f['sample_ids']
        hashes=f['matrix_hashes']
        check(np.array_equal(ids,np.array([f'wm_{i:05d}' for i in range(38015)])) and
              hashes.shape==ids.shape,'全库标识不符')
        check([len(split[k]) for k in ('train_ids','val_ids','test_ids')]==[30411,3802,3802],
              '原始分区数量')
        take=validate_partition(split,ids,hashes)
        w,y=f['wafers'][take],f['y'][take]
    check(w.shape==(3802,52,52) and np.isin(w,[0,1,2]).all() and w.any(axis=(1,2)).all(),
          '原始矩阵格式')
    h=hashes[take]
    check(np.array_equal([wafer_hash(m) for m in w],h),'逐图摘要不符')
    idx=Index(ids[take],y,h,False)
    check(np.array_equal(canonical(idx.ids,h,y,w),idx.rep),'重复矩阵核对失败')
    return idx,w


def parser():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--open-test',choices=[VERSION],help='仅在已获正式开测授权时指定训练版本')
    mode.add_argument('--weights-only',action='store_true',help='使用 GPU 核验已有权重，不读取样本')
    p.add_argument('--weights-root',type=Path,required=True,help='包含 runs 的已授权权重根目录')
    p.add_argument('--preflight',help='通过复核的开发预检批次名')
    p.add_argument('--resume',help='仅恢复同版本且未完成的正式批次')
    return p


def main():
    p=parser()
    args=p.parse_args()
    if args.weights_only and args.resume:
        p.error('只核验权重时不能续跑')
    if args.open_test and not args.preflight:
        p.error('正式执行须提供通过的预检批次')
    jobs,plan=load_plan()
    if args.open_test:
        dev=batch_path(True,args.preflight)
        done=verify_batch(dev,True)
        check(done['checks']['matched_paired_rows']==66636 and
              done['checks']['matched_summaries']==108 and done['checks']['matched_combinations']==576,
              '开发基准未复核')
    engine=Engine(plan)
    check_gpu(engine.config)
    print('GPU',engine.config['gpu'],engine.config['device'],'float32 / batch 64',flush=True)
    if args.weights_only:
        engine.verify_weights(args.weights_root,jobs,plan)
        return
    check(args.open_test==VERSION,'没有开测指令')
    if args.resume:
        run=batch_path(False,args.resume)
        check((run/'protocol.json').is_file() and (run/'predictions').is_dir()
              and not (run/'complete.json').exists(),'只允许续跑未完成的正式批次')
    else:
        run=new_run(False)
    with record_errors(run):
        details=dict(engine=engine.config,preflight=args.preflight,
                     preflight_receipt=file_sha(dev/'complete.json'),raw_sha256=RAW_SHA,
                     split_sha256=SPLIT_SHA,order='split ID order',dedup='smallest ID per matrix')
        initialize(run,False,details)
        engine.verify_weights(args.weights_root,jobs,plan)
        idx,wafers=formal_inputs(args.open_test)
        save_index(run,idx)
        x=engine.prepare(wafers)

        def predict(job):
            engine.load(args.weights_root,job,plan)
            return engine.forward(x)

        for i,j in enumerate(jobs,1):
            status=put_item(run,idx,j,lambda:predict(j))
            print(f'PREDICT {i}/36 {j.name} {status}',flush=True)
        files,stats=recompute(run,False)
        finish(run,False,files,dict(original_predictions=len(x)*len(jobs),
               primary_predictions=int(idx.main.sum())*len(jobs),
               comparisons=len(stats['intervals']),holm_family=len(stats['tests'])))
    print('正式测试批次已保存',run)


if __name__=='__main__':
    main()
