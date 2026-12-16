"""Receive the fixed Colab output, bind rows to the local labels and score with the original v1.1 code."""
from pathlib import Path
import argparse
import io
import json
import sys
import zipfile
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import gpu_test36 as gpu
from protocol import (DEST, VERSION, CSV_SHA, PLAN_SHA, RAW_SHA, SPLIT_SHA, REPLAY_SHA,
                      configuration, check, check_gpu, read_verified, sha, arrays, file_sha, decode, load_plan)
from inference import validate_sources
from archive_io import (batch_path, initialize, record_errors, save_index, same_or_new,
                        put_item, load_item, recompute, finish, verify_batch)
from formal import formal_inputs

LOCAL = DEST/'正式测试交接'/gpu.RUN
WORKER_SHA = '31f5f9c196b3b249f628d0611ac9ac4c839c80d8c432bb4e919e7adc5618cb03'


def locked_selection():
    jobs, ap = load_plan()
    check(file_sha(HERE/'gpu_test36.py')==WORKER_SHA, 'GPU 程序变化')
    handoff=json.loads(read_verified(LOCAL/'release_local.json',gpu.LOCAL_RECEIPT))
    check(handoff['run']==gpu.RUN and handoff['input_sha256']==gpu.INPUT_SHA and
          handoff['plan_sha256']==PLAN_SHA and handoff['selection_sha256']==CSV_SHA and
          handoff['raw_sha256']==RAW_SHA and handoff['split_sha256']==SPLIT_SHA and
          handoff['preflight_sha256']==gpu.DEV_RECEIPT and handoff['release']==ap['release']
          and handoff['authorized'] and not handoff['test_labels_in_upload'], '本地交接凭据不匹配')
    dev = batch_path(True,gpu.DEV_BATCH)
    done=json.loads(read_verified(dev/'complete.json',gpu.DEV_RECEIPT))
    saved=json.loads(read_verified(dev/'protocol.json',done['files']['protocol.json']))
    check(not done['test_used'] and saved['config']==configuration() and saved['split']=='standard.val'
          and done['checks']['matched_paired_rows']==66636 and done['checks']['matched_summaries']==108
          and done['checks']['matched_combinations']==576, '本地统计程序与已通过的预检版本不符')
    return jobs,ap,handoff


def receive(archive,summary,jobs,ap):
    meta=json.loads(summary)
    check(meta['run']==gpu.RUN and meta['version']==VERSION and meta['finished']==36
          and meta['rows']==3802 and meta['predictions']==136872 and meta['test_used'] is True
          and meta['labels_loaded'] is False and meta['input_sha256']==gpu.INPUT_SHA
          and meta['selection_sha256']==CSV_SHA and meta['archive']==gpu.RESULT
          and meta['archive_sha256']==sha(archive),'云端汇总或结果包摘要不符')
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        names={j.name+'.npz' for j in jobs}
        check(len(z.namelist())==38 and set(z.namelist())==names|{'protocol.json','files.json'}
              and all(a.file_size<1_000_000 for a in z.infolist()), '云端归档成员不符')
        p=z.read('protocol.json')
        bound=sha(p)
        check(bound==meta['protocol_sha256'],'推理记录摘要不符')
        doc=json.loads(p)
        expectation=dict(run=gpu.RUN,version=VERSION,split='standard.test',test_used=True,
                         labels_loaded=False,input_sha256=gpu.INPUT_SHA,local_receipt=gpu.LOCAL_RECEIPT,
                         kit_sha256=gpu.KIT_SHA,program_sha256=WORKER_SHA,preflight=gpu.DEV_BATCH,
                         preflight_receipt=gpu.DEV_RECEIPT,plan_sha256=PLAN_SHA,selection_sha256=CSV_SHA,
                         rows=3802,order='split row zero-based')
        check(all(doc.get(k)==v for k,v in expectation.items()),'GPU 推理批次与交接不符')
        check_gpu(doc['engine'])
        check(doc['engine']==meta['engine'] and doc['engine']['loader_sha256']==REPLAY_SHA
              and doc['engine']['source_sha256']==validate_sources(ap), '模型代码不匹配')
        local=configuration()
        cloud=doc['config']
        # The verified local environment does all scoring. Preserve the cloud inference versions separately.
        check(local.keys()==cloud.keys() and all(cloud[k]==v for k,v in local.items()
              if k not in ('python','numpy','scipy')), '核心代码或统计口径改变')
        digests=json.loads(z.read('files.json'))
        check(set(digests)==names,'逐项清单不全')
        predictions={}
        for j in jobs:
            name=j.name+'.npz'
            raw=z.read(name)
            check(sha(raw)==digests[name], '单项摘要不符 '+j.name)
            predictions[j.name]=gpu.unpack_output(raw,j,bound)
    return doc,predictions


def score(archive_path, summary_path):
    jobs,ap,handoff=locked_selection()
    summary=summary_path.read_bytes()
    archive=archive_path.read_bytes()
    doc,logits=receive(archive,summary,jobs,ap)
    run=batch_path(False,gpu.RUN)
    if (run/'complete.json').exists():
        verify_batch(run,False)
        read_verified(run/'cloud'/gpu.RESULT,sha(archive))
        read_verified(run/'cloud'/'summary.json',sha(summary))
        print('同一批次已完成并核验',run)
        return
    idx,wafers=formal_inputs(VERSION)
    row,cloud_images=gpu.images(LOCAL)
    mapping=arrays(read_verified(LOCAL/'行号映射_仅本地.npz',handoff['rowmap_sha256']))
    check(np.array_equal(row,mapping['row']) and np.array_equal(cloud_images,wafers)
          and np.array_equal(idx.ids,mapping['ids']) and np.array_equal(idx.hashes,mapping['image_hashes'])
          and np.array_equal(idx.main,mapping['main']), '测试行号、矩阵或去重映射不符')
    for j in jobs:
        idx.validate_pred(decode(logits[j.name])[1])
    details=dict(engine=doc['engine'],preflight=gpu.DEV_BATCH,preflight_receipt=gpu.DEV_RECEIPT,
                 raw_sha256=RAW_SHA,split_sha256=SPLIT_SHA,order='split ID order',
                 dedup='smallest ID per matrix',cloud_runtime=doc['config'],
                 inference='Colab GPU',scoring='local',cloud_archive_sha256=sha(archive),
                 cloud_summary_sha256=sha(summary),handoff_sha256=gpu.LOCAL_RECEIPT,
                 worker_sha256=WORKER_SHA,receiver_sha256=file_sha(Path(__file__)))
    run.mkdir(parents=True,exist_ok=True)
    (run/'predictions').mkdir(exist_ok=True)
    with record_errors(run):
        initialize(run,False,details)
        (run/'cloud').mkdir(exist_ok=True)
        same_or_new(run/'cloud'/gpu.RESULT,archive)
        same_or_new(run/'cloud'/'summary.json',summary)
        for name in ['release_local.json','云端交接.json']:
            same_or_new(run/'cloud'/name,(LOCAL/name).read_bytes())
        for name in ['gpu_test36.py','score_test36.py','Formal36_TEST_GPU_v1_1.ipynb']:
            same_or_new(run/'code'/(name+'.txt'),(HERE/name).read_bytes())
        save_index(run,idx)
        for j in jobs:
            put_item(run,idx,j,lambda:logits[j.name])
            check(np.array_equal(load_item(run,idx,j),logits[j.name]),'归档与云端预测不符 '+j.name)
        files,stats=recompute(run,False)
        finish(run,False,files,dict(original_predictions=len(idx.ids)*len(jobs),
               primary_predictions=int(idx.main.sum())*len(jobs),
               comparisons=len(stats['intervals']),holm_family=len(stats['tests'])))
    verify_batch(run,False)
    print('正式测试计分与归档复算通过',run/'正式测试结果.md')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--summary',type=Path,required=True)
    args=p.parse_args()
    score(args.archive,args.summary)
