"""Build and audit Order34 samples from comp_gen.train. No high-order data as inputs."""
from __future__ import annotations
import argparse
import csv
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

from src import LABEL_ORDER
from src.archive import verify_document
from src.augment import (extract_donor_foreground, extract_scratch_candidate,
                         verify_local_transplant_manifest)
from src.dataset import (hash_wafer, label_to_fine_class, load_data, verify_split_integrity)
from src.paths import REPO_ROOT, file_sha256

HERE = Path(__file__).resolve().parent
VERSION = "Order34_v1"
N = 2253
RAW = "fedda62cc26cdb67"
SPLIT = "4bc5da55f847e321"
B6 = "synthetic/local_transplant_all13_pairs.jsonl"
ARMS = {"H0": "B6_local_all13", "H1": "keep_LS", "H2": "keep_center_edge",
        "H3": "random_host", "H4": "dense_donor", "H5": "single_donors"}
CONTEXTS = ("C+EL", "C+ER", "D+EL", "D+ER")
PAIRS = [(g, p) for p in ("L+S", "L", "S") for g in CONTEXTS]
PAIRS += [(g, "L+S") for g in ("C", "D", "EL", "ER")]
QUOTA = {pair: N // 16 + int(j < N % 16) for j, pair in enumerate(PAIRS)}
K3 = np.ones((3,3), np.uint8)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def inputs():
    d = load_data()
    path = REPO_ROOT / "splits/comp_gen.json"
    sp = json.loads(path.read_text(encoding="utf8"))
    verify_document("splits/comp_gen.json", sp)
    verify_document("splits/standard.json", json.loads(path.with_name("standard.json").read_text(encoding="utf8")))
    verify_split_integrity(d, sp, split_file=path, require_parent=True)
    require((d.dataset_fingerprint,sp["split_fingerprint"]) == (RAW,SPLIT), "Dataset or split drift")
    require(len(sp["train_ids"]) == 9011 and len(sp["val_ids"]) == 2102, "Wrong split size")
    return d, sp


def dense(fail):
    return fail & (nd.convolve(fail.astype(np.uint8), K3, mode="constant") >= 5)


def loc_component(fail):
    # The old B6 always used L as host and had no standalone L extractor.
    n5 = nd.convolve(fail.astype(np.uint8), np.ones((5,5),np.uint8), mode="constant")
    core = dense(fail) & (n5>=10)
    lab, n = nd.label(core,K3)
    if not n:
        return core
    region = lab == (np.argmax(np.bincount(lab.ravel())[1:])+1)
    return region | (nd.binary_dilation(region,structure=K3) & fail & (n5>=9))


def components(w, cls, valid):
    # Use original coordinate system, normalize only scratch overspill outside the common disk.
    w = np.where(valid,w,0).astype(np.uint8)
    fail = w==2
    masks = {}
    fallback = []
    for key in cls.split("+"):
        if key=="L":
            masks[key] = loc_component(fail)
        else:
            sample = w.copy()
            if key=="S" and "L" in masks:
                sample[masks["L"]] = 1
            mask, info = extract_donor_foreground(sample,key)
            masks[key] = mask & fail
            if info.get("used_fallback"):
                fallback.append(key)
    return masks, fallback


def generate(d, sp):
    manifest = [json.loads(s) for s in (REPO_ROOT/B6).read_text(encoding="utf8").splitlines() if s]
    verify_document(B6,manifest)
    old = verify_local_transplant_manifest(d,sp,REPO_ROOT/B6)
    require(old["num_pairs"]==N and old["pairs_fingerprint"]=="1dcd0ed3cd25a1f6","Wrong B6 manifest")
    print("Verified 2,253 original B6 reconstructions",flush=True)
    ix = d.id_to_index
    buckets = defaultdict(list)
    for sid in sp["train_ids"]:
        buckets[d.fine_classes[ix[sid]]].append(sid)
    v = d.wafers[ix[buckets["Normal"][0]]]!=0
    require(v.sum()==2061,"Unexpected canonical disk")
    rng = np.random.default_rng(20261215)
    count = Counter()
    alt_count = Counter()
    rejected = Counter()
    excluded = defaultdict(set)

    @lru_cache(None)
    def candidate(sid):
        i = ix[sid]
        w = d.wafers[i]
        require(np.all(w[v]!=0), "Unexpected internal hole")
        f = (w==2)&v
        masks, fb = components(w,d.fine_classes[i],v)
        fg = np.logical_or.reduce(list(masks.values()))
        ok = all(a.sum()>=5 for a in masks.values()) and "S" not in fb
        if not ok:
            excluded[d.fine_classes[i]].add(sid)
        return f, masks, fg, dense(f), fb, ok

    def order(cls, used):
        pool = list(buckets[cls])
        rng.shuffle(pool)
        return sorted(pool,key=used.__getitem__)

    @lru_cache(None)
    def single(sid):
        w = d.wafers[ix[sid]]
        if d.fine_classes[ix[sid]]=="S":
            return extract_scratch_candidate(w)[0] & v
        return dense((w==2)&v)

    def donors(p, psid, gfail, avoid):
        parts = {}
        for key in p.split("+"):
            choices = [psid] if p==key else order(key,alt_count)
            for sid in choices:
                if sid in avoid or not candidate(sid)[-1]:
                    continue
                m = single(sid)
                if (m & ~gfail).sum()<5:
                    continue
                parts[key]=(sid,m)
                break
            else:
                return None
        if len(parts)==2:
            a,b = parts["L"][1],parts["S"][1]
            if min((a & ~(b|gfail)).sum(), (b & ~(a|gfail)).sum())<5:
                return None
        return parts

    images = {arm:[] for arm in ARMS if arm!="H0"}
    rows, masks_g, masks_p, ys = [], [], [], []
    for group_no, ((g,p),n) in enumerate(QUOTA.items()):
        rand = rng.permutation(np.arange(n))%2
        if group_no%2:
            rand = 1-rand
        gs = order(g,count)
        ps = order(p,count)
        taken, alt_used = set(), set()
        j = 0
        for pid in ps:
            pf,pm,pfg,_,pfb,pok = candidate(pid)
            if not pok:
                continue
            for gid in gs:
                if gid in taken:
                    continue
                gf,gm,gfg,gd,gfb,gok = candidate(gid)
                if not gok:
                    continue
                gnew = {k:int((m & ~pf).sum()) for k,m in gm.items()}
                pnew = {k:int((m & ~gf).sum()) for k,m in pm.items()}
                if min(*gnew.values(),*pnew.values())<5 or any((m & gd & ~pf).sum()<3 for m in gm.values()):
                    rejected["little_visible_support"]+=1
                    continue
                alt = donors(p,pid,gf,alt_used)
                if alt is None:
                    rejected["single_donor_support"]+=1
                    continue
                break
            else:
                continue
            taken.add(gid)
            count[pid]+=1
            count[gid]+=1
            for sid,_ in alt.values():
                alt_used.add(sid)
                alt_count[sid]+=1
            mode = "H2" if rand[j] else "H1"
            a = pf | gfg
            b = gf | pfg
            outputs = dict(H1=a,H2=b,H3=b if rand[j] else a,H4=pf|gd,
                           H5=gf|np.logical_or.reduce([m for _,m in alt.values()]))
            for arm,mask in outputs.items():
                images[arm].append(v.astype(np.uint8)+mask.astype(np.uint8))
            y = np.maximum(d.y[ix[pid]],d.y[ix[gid]])
            ys.append(y)
            masks_g.append(gfg)
            masks_p.append(pfg)
            rows.append(dict(slot=len(rows),target=label_to_fine_class(y),order=int(y.sum()),g=g,p=p,
                             g_id=gid,p_id=pid,random_host=mode,
                             H5_L=alt["L"][0] if "L" in alt else "", H5_S=alt["S"][0] if "S" in alt else "",
                             g_fg=int(gfg.sum()),p_fg=int(pfg.sum()),
                             H1_added=int((gfg & ~pf).sum()),H2_added=int((pfg & ~gf).sum()),
                             H1_overlap=round(float((gfg & pf).sum()/gfg.sum()),6),
                             H2_overlap=round(float((pfg & gf).sum()/pfg.sum()),6),
                             min_added_per_label=min(*gnew.values(),*pnew.values()),
                             fallback="+".join(gfb+pfb),
                             **{"new_"+k:gnew.get(k,pnew.get(k,0)) for k in ("C","D","EL","ER","L","S")}))
            j+=1
            if j==n:
                break
        require(j==n, f"Only {j} usable pairs of {n} for {g}+{p}")
        print(g,p,n,flush=True)
    data = {arm:np.stack(items) for arm,items in images.items()}
    data.update(H0=old["wafers"],y0=old["y"].astype(np.uint8), y=np.stack(ys).astype(np.uint8),
                g_fg=np.stack(masks_g),p_fg=np.stack(masks_p),valid=v)
    return data,rows,dict(excluded={k:sorted(s) for k,s in excluded.items()},
                          rejected_attempts=dict(rejected),b6_pool=old["synthetic_fingerprint"])


def validate(d, sp, z, rows):
    require(len(rows)==N,"Pool size")
    v=z["valid"]
    ids=set(sp["train_ids"])
    ix=d.id_to_index
    def raw(sid):
        require(sid in ids,"Source outside comp_gen.train")
        return (d.wafers[ix[sid]]==2)&v
    ref = next(d.wafers[ix[t]] for t in sp["train_ids"] if d.fine_classes[ix[t]]=="Normal")
    require(v.dtype==bool and np.array_equal(v,ref!=0), "Disk mismatch")
    require(z["y"].shape==z["y0"].shape==(N,8),"Label shape")
    require(all(z[k].shape==(N,52,52) and z[k].dtype==bool for k in ("g_fg","p_fg")),"Mask shape")
    records = [json.loads(t) for t in (REPO_ROOT/B6).read_text(encoding="utf8").splitlines() if t]
    verify_document(B6,records)
    require(len(records)==N and all(hash_wafer(w)==r["local_wafer_hash"] and np.array_equal(y,r["label"])
            and r["host_id"] in ids and r["donor_id"] in ids
            for w,y,r in zip(z["H0"],z["y0"],records)),"B6 mismatch")
    require(Counter((r["g"],r["p"]) for r in rows)==Counter(QUOTA),"Combination imbalance")
    for arm in ARMS:
        a=z[arm]
        require(a.shape==(N,52,52) and a.dtype==np.uint8 and a.max()<=2,arm+" shape or values")
        require(np.all((a!=0)==v),arm+" wafer validity")
        require(len({hash_wafer(w) for w in a})==N,arm+" duplicate map")
    unique=defaultdict(set)
    @lru_cache(None)
    def s_mask(sid):
        return extract_scratch_candidate(d.wafers[ix[sid]])[0]&v
    for i,r in enumerate(rows):
        gid,pid=r["g_id"],r["p_id"]
        gf,pf=raw(gid),raw(pid)
        gc,pc=r["g"],r["p"]
        require(d.fine_classes[ix[gid]]==gc and d.fine_classes[ix[pid]]==pc, "Source class")
        for sid in [gid,pid]:
            require(sid not in unique[gc,pc], "Source reused in combination")
            unique[gc,pc].add(sid)
        y=np.maximum(d.y[ix[gid]],d.y[ix[pid]])
        require(np.array_equal(y,z["y"][i]) and int(r["slot"])==i and int(r["order"])==int(y.sum())
                and r["target"]==label_to_fine_class(y), "Target mismatch")
        gfg,pfg=z["g_fg"][i],z["p_fg"][i]
        require(not (gfg&~gf).any() and not (pfg&~pf).any(),"Invented pixel")
        require((gfg&~pf).sum()==int(r["H1_added"]) and (pfg&~gf).sum()==int(r["H2_added"])
                and min(int(r["H1_added"]),int(r["H2_added"]))>=5, "Invisible donor")
        expected={"H1":pf|gfg,"H2":gf|pfg,"H4":pf|dense(gf),"H5":gf.copy()}
        require(r["random_host"] in ("H1","H2"), "Invalid host")
        expected["H3"]=expected[r["random_host"]]
        for key in ("L","S"):
            sid=r["H5_"+key]
            require(bool(sid)==(key in pc),"Incorrect H5 targets")
            if sid:
                f=raw(sid)
                require(d.fine_classes[ix[sid]]==key,"Incorrect H5 source")
                expected["H5"] |= dense(f) if key=="L" else s_mask(sid)
        for arm,m in expected.items():
            require(np.array_equal(m,z[arm][i]==2),f"{arm} reconstruction error at {i}")


def load_pool(path, d, sp):
    path=Path(path)
    qa=json.loads((path/"qa.json").read_text(encoding="utf8"))
    require((qa["version"],qa["raw"],qa["split"])==(VERSION,RAW,SPLIT),"Wrong pool")
    for name in ["pairs.csv","order34_pools.npz"]:
        require(file_sha256(path/name)==qa["sha256"][name],"Hash mismatch: "+name)
    with np.load(path/"order34_pools.npz",allow_pickle=False) as data:
        z=dict(data)
    with (path/"pairs.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    validate(d,sp,z,rows)
    return z,rows,qa


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    d,sp=inputs()
    z,rows,stats=generate(d,sp)
    validate(d,sp,z,rows)
    np.savez_compressed(out/"order34_pools.npz",**z)
    with (out/"pairs.csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    qa=dict(version=VERSION,raw=RAW,split=SPLIT,generator_seed=20261215,per_arm=N,
            counts=Counter(r["target"] for r in rows),H3=Counter(r["random_host"] for r in rows),
            donor_overlap_ge_half={a:sum(r[a+"_overlap"]>=.5 for r in rows) for a in ["H1","H2"]},
            primary_sources={k:len(set(r[k] for r in rows)) for k in ["g_id","p_id"]},
            arm_mean_fail={a:round(float((z[a]==2).sum()/(N*z["valid"].sum())),6) for a in ARMS},
            fallback_slots=sum(bool(r["fallback"]) for r in rows),**stats,
            sha256={n:file_sha256(out/n) for n in ["order34_pools.npz","pairs.csv"]})
    (out/"qa.json").write_text(json.dumps(qa,indent=2),encoding="utf8")
    print({k:v for k,v in qa.items() if k!="excluded"})


if __name__=="__main__":
    main()
