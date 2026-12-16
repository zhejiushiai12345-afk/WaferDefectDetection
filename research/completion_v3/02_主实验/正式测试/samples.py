"""Matrix-level split checks, one canonical row per identical map and original-row mapping."""
from collections import Counter
from dataclasses import dataclass
import re

import numpy as np

from protocol import LABELS, LEVELS, check, csv_bytes, labels, sha

COMBOS = sorted(('C+EL+L C+EL+S C+ER+L C+ER+S C+L+S D+EL+L D+EL+S D+ER+L D+ER+S D+L+S '
                 'EL+L+S ER+L+S C+EL+L+S C+ER+L+S D+EL+L+S D+ER+L+S').split())


def wafer_hash(w):
    return sha(np.ascontiguousarray(w, dtype=np.uint8).tobytes())


def canonical(ids, hashes, truth, wafers=None):
    check(len(ids)==len(hashes)==len(truth)==len(set(ids)), '重复或错位的原始 ID')
    first = {}
    for i in sorted(range(len(ids)), key=lambda k:ids[k]):
        k = first.setdefault(hashes[i], i)
        if k!=i:
            check(np.array_equal(truth[k],truth[i]), '同图异标')
            if wafers is not None:
                check(np.array_equal(wafers[k],wafers[i]), '同摘要异矩阵')
    return np.array([first[h] for h in hashes], dtype=np.int64)


def validate_partition(split, ids, hashes):
    check(len(ids)==len(hashes)==len(set(ids)), '原始 ID 重复或不完整')
    pos = {key:i for i,key in enumerate(ids)}
    parts = [split[k] for k in ('train_ids','val_ids','test_ids')]
    flat = [key for group in parts for key in group]
    check(len(flat)==len(set(flat)) and set(flat)==set(ids), '分区 ID 重叠、缺失或未知')
    hs = [{hashes[pos[s]] for s in g} for g in parts]
    check(not any(hs[i]&hs[j] for i,j in ((0,1),(0,2),(1,2))), '分区矩阵交叉')
    return np.array([pos[s] for s in parts[2]],dtype=int)


@dataclass
class Index:
    ids: np.ndarray
    truth: np.ndarray
    hashes: np.ndarray
    development: bool

    def __post_init__(self):
        check(self.ids.shape==self.hashes.shape==(3802,) and self.truth.shape==(3802,8)
              and np.isin(self.truth,[0,1]).all(), '索引行数或标签异常')
        check(all(re.fullmatch('wm_[0-9]{5}',s) for s in self.ids)
              and all(re.fullmatch('[a-f0-9]{64}',s) for s in self.hashes), 'ID 或矩阵摘要格式异常')
        self.truth = self.truth.astype(bool)
        self.order = self.truth.sum(1)
        check(np.bincount(self.order).tolist()==[100,702,1300,1300,400], '原始各阶数量')
        self.combo = np.array([labels(row) for row in self.truth])
        self.level = np.array([LEVELS[max(0,k-2)] for k in self.order])
        self.rep = canonical(self.ids,self.hashes,self.truth)
        unique = self.rep==np.arange(len(self.ids))
        self.low = self.order<=2
        # The old development protocol explicitly used all 2,102 low-order rows.
        self.main = unique | (self.low & self.development)
        self.unique = unique
        check(unique.sum()==(3698 if self.development else 3702), '唯一矩阵数不符')
        check(np.bincount(self.order[self.main]).tolist()==[100,702,1300,1200,400], '主表分母')
        check(Counter(self.combo[self.main & ~self.low])==Counter({c:100 for c in COMBOS}),
              '16 种高阶组合或各组分母不符')

    def packed(self):
        return dict(ids=self.ids,truth=self.truth.astype(np.uint8),matrix_sha=self.hashes,
                    labels=np.array(LABELS),representative=self.ids[self.rep],main=self.main,
                    development=np.bool_(self.development))

    def table(self):
        return csv_bytes(['序号','样本ID','矩阵SHA256','八位真值','真实组合','真实阶数','同图首ID',
                          '重复图','主表保留','输出来源'],
                         ((i+1,s,h,''.join(map(str,y.astype(int))),self.combo[i],self.order[i],
                           self.ids[self.rep[i]],int(not self.unique[i]),int(self.main[i]),
                           ('开发归档' if self.main[i] else '开发重复映射还原') if self.development
                           else '原始记录推理')
                          for i,(s,h,y) in enumerate(zip(self.ids,self.hashes,self.truth))))

    def validate_pred(self,pred):
        check(pred.shape==self.truth.shape and pred.dtype==bool, '预测行列异常')
        check(np.array_equal(pred,pred[self.rep]), '相同矩阵的预测标签不一致')

    def groups(self,raw=False):
        for lev in LEVELS:
            select = self.level==lev
            if not raw:
                select &= self.main
            yield lev, np.flatnonzero(select)


def index_from_archive(z,development):
    check(z['development'].item()==development and z['labels'].tolist()==LABELS, '索引协议')
    idx = Index(z['ids'],z['truth'],z['matrix_sha'],development)
    expected = idx.packed()
    check(z.keys()==expected.keys() and all(np.array_equal(z[k],v) for k,v in expected.items()),
          '归档映射不符')
    return idx
