"""Reconstruct each pair from raw training examples and independently check scheduled input banks."""
from prepare import *
from schedule import audit, read_npz
from src.augment import is_legal_low_order_soft_pair
import base64
def report():
    low=read_npz('low.npz');z=read_npz('aug.npz')
    ids=low['ids'];y=low['y'];w=low['w'];v=w[(y.sum(1)==0).argmax()]!=0
    require(len(set(ids)&set(low['val_ids']))==0 and y.sum(1).max()==2 and low['vy'].sum(1).max()==2,'partition')
    require(np.array_equal(low['pos'],compute_pos_weight(y)),'weights')
    rows=tab(OUT/'pairs.csv'); groups=defaultdict(list);feedback=[]; chosen=[]; gallery=[]
    rng=np.random.default_rng(SEED+77)
    @lru_cache(None)
    def masks(i):return components(w[i],label_to_fine_class(y[i]),v)
    for k,r in enumerate(rows):
        h=z['host'][k];d=z['donor'][k]
        require(r['host_id']==ids[h] and r['donor_id']==ids[d],'source trace')
        require(np.array_equal(y[h]+y[d],z['y'][k]) and r['target']==label_to_fine_class(z['y'][k]),'truth')
        require(sorted([y[h].sum(),y[d].sum()])==([1,2] if r['order']=='3' else [2,2]),'recipe')
        hm,hfb=masks(h);dm,dfb=masks(d);hf=(w[h]==2)&v;df=(w[d]==2)&v
        require(all((a&~hf).sum()>=5 for a in dm.values()) and all((a&dense(hf)&~df).sum()>=3 for a in hm.values()),'support')
        require('S' not in hfb+dfb and np.array_equal(z['donor_mask'][k],np.logical_or.reduce(list(dm.values()))),'foreground')
        for name,which,m in [('local','local_hash',z['donor_mask'][k]),('union','or_hash',df)]:
            a=z[name][k]
            require(hash_wafer(a)==r[which] and np.array_equal(a,v.astype(np.uint8)+(hf|m).astype(np.uint8)),'map')
        i,j=z['ma'][k],z['mb'][k]
        require(i!=j and np.array_equal(w[i]!=0,w[j]!=0) and is_legal_low_order_soft_pair(y[i],y[j])[0] and 0<z['lam'][k]<1,'mix')
        require(y[z['fill'][k]].sum()==2,'filler')
        groups[r['target']].append(k)
    hist=Counter(np.r_[z['host'],z['donor']])
    require(len(groups)==16 and all(len(set(z[a][g]))==315 for g in groups.values() for a in ['host','donor']),'unique')
    def shape_stats(arr):
        bad=arr==2
        adj=nd.convolve(bad.astype('uint8'),np.ones((1,3,3),np.uint8),mode='constant')
        density=bad.sum((1,2))/v.sum()
        lab=[nd.label(m,np.ones((3,3)))[1] for m in bad]
        return [float(x) for x in np.quantile(density,[.1,.5,.9])]+[float(np.mean(((adj==1)&bad).sum((1,2)))),float(np.mean(lab))]
    for target,sub in groups.items():
        require(Counter(z['block'][sub])=={0:105,1:105,2:105},target)
        selected=set(rng.choice(sub,size=3,replace=False).tolist())
        top=max((i for i in sub if i not in selected),key=lambda i:float(rows[i]['overlap']))
        cases=selected|{top}|{i for i in sub if rows[i]['fallback']}
        for i in sorted(cases):
            chosen.append((i,'回退' if rows[i]['fallback'] else '高遮挡' if i==top else '随机'))
        support=[{**json.loads(rows[i]['added_per_class']),**json.loads(rows[i]['host_dense'])} for i in sub]
        more=[min([s[x] for s in support]) if x in support[0] else '' for x in ('S','EL','ER')]
        feedback.append([target,len(sub),len(set(z['host'][sub])|set(z['donor'][sub])),
            max(hist[i] for i in np.r_[z['host'][sub],z['donor'][sub]]),sum(bool(rows[i]['fallback']) for i in sub),
            max(float(rows[i]['overlap']) for i in sub),*more,*shape_stats(z['local'][sub]),*shape_stats(z['union'][sub])])
    with (QA/'逐组合检查.csv').open('w',encoding='utf-8-sig',newline='') as f:
        h=['失效率P10','失效率中位','失效率P90','平均孤点','平均连通域']
        cw=csv.writer(f);cw.writerow(['目标','数量','不同源图','跨组合最高复用','回退','最大遮挡比例','S最小支持点','EL最小密集点','ER最小密集点',*['局部'+k for k in h],*['整图'+k for k in h]]);cw.writerows(feedback)
    rng.shuffle(chosen);keys=[];sheet=[]
    for n,(k,why) in enumerate(chosen,1):
        order=['local','union'];rng.shuffle(order)
        b64=lambda a:base64.b64encode(np.ascontiguousarray(a,dtype=np.uint8).tobytes()).decode('ascii')
        gallery.append([n,rows[k]['target'],*[b64(a) for a in (w[z['host'][k]],w[z['donor'][k]],z[order[0]][k],z[order[1]][k])]])
        keys.append(dict(编号=n,slot=k,类型=why,甲=order[0],乙=order[1]))
        sheet.append(dict(编号=n,目标=rows[k]['target'],甲是否保留各缺陷='',乙是否保留各缺陷='',疑似遮挡或伪影='',备注=''))
    write(QA/'复核后揭盲.csv',keys)
    for rev in (1,2):
        file=QA/f'复核人{rev}.csv'
        if not file.exists():write(file,sheet)
    page="""<!doctype html><html lang=zh-CN><meta charset=utf-8><title>合成样本双人复核</title>
<style>body{background:#f0f4f6;font:16px/1.5 'Microsoft YaHei',sans-serif;color:#153650;max-width:1040px;margin:24px auto;padding:12px}section{background:white;border-radius:12px;padding:16px 20px;margin-bottom:16px}article{display:flex;justify-content:space-around;gap:6px;text-align:center}div{width:24%}canvas{display:block;width:100%;image-rendering:pixelated}b{color:#006a60}h1{font-size:26px}</style>
<h1>同源图检查 · 仅训练侧</h1><p>深色为失效格，浅色为正常格。左右对照原图，独立检查甲、乙中每类目标缺陷是否可辨，重点看划痕、边缘和遮挡。两人分填复核表后才揭盲，记录分歧。若发现问题应回查整类配方，在训练前统一修订。</p><main></main>
<script>const data=DATA;for(const [n,k,...w] of data){const root=document.createElement('section');root.innerHTML='<b>#'+n+'　'+k+'</b><article></article>';document.querySelector('main').appendChild(root);w.forEach((a,i)=>{const d=document.createElement('div');d.textContent=['底图','提供图','甲','乙'][i];const c=document.createElement('canvas');c.width=c.height=52;d.appendChild(c);root.querySelector('article').appendChild(d);const g=c.getContext('2d'),m=atob(a);for(let j=0;j<2704;j++){g.fillStyle=['#ffffff','#dae8eb','#174b63'][m.charCodeAt(j)];g.fillRect(j%52,Math.floor(j/52),1,1)}})}</script></html>"""
    (QA/'拼接图检查.html').write_text(page.replace('=DATA;','='+json.dumps(gallery)+';'),encoding='utf8')
    checks=audit(z,B/'主实验登记.csv')
    require([r[-1] for r in checks]==[r['sha256'] for r in tab(OUT/'draws.csv')],'draw digest')
    result=dict(training_n=len(ids),val_n=len(low['val_ids']),pairs=len(rows),paired_methods=2,targets=len(groups),triple=int((z['y'].sum(1)==3).sum()),four=int((z['y'].sum(1)==4).sum()),pool_unique_sources=len(hist),max_reuse=max(hist.values()),max_overlap=max(float(r['overlap']) for r in rows),fallback_count=sum(bool(r['fallback']) for r in rows),sample_pairs=len(gallery),human_review='pending',weight=low['pos'].tolist(),epoch_checks=len(checks))
    put(OUT/'check.json',result);print(result)
if __name__=='__main__':report()
