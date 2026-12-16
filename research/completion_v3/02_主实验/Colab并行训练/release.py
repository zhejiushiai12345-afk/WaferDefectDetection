"""Build a deterministic, training-only Colab zip and two independent notebook frontends."""
from pathlib import Path
import json, csv, zipfile, hashlib
from schedule import LANES,lane,sha
K=Path(__file__).resolve().parent;P=K.parents[1];B=K.parent
R=P/'03_代码与复现/WaferDefectDetection'
target=K/'交付';target.mkdir(exist_ok=True)
def digest(data):return hashlib.sha256(data).hexdigest()
def encode(obj):return (json.dumps(obj,indent=2,ensure_ascii=False)+'\n').encode('utf8')
def notebook(seed,hashcode,arc):
    scope='L0 → M → C0' if seed==42 else 'M → L0 → C0'
    cells=[]
    def md(txt):cells.append(dict(cell_type='markdown',metadata={},source=txt.splitlines(True)))
    def py(txt):cells.append(dict(cell_type='code',metadata={},source=txt.splitlines(True),execution_count=None,outputs=[]))
    md(f"""# AP6 · 独立训练 {seed}
本笔记本固定处理种子 **{seed}**，默认顺序为 **{scope}**。两份笔记本共用一份只读输入。只有一块 GPU 时先后运行两份即可。只打开一个本种子运行时。不要在两台机器启动同一组和同一种子。

把同目录的 **{arc}** 放入自己的 Google 云端硬盘 **我的云端硬盘 / Wafer_Completion_v3**。在 Colab 选 GPU，每个运行时单独授权挂载。前三步仅校验，最后一步单独开启训练。不要反复运行已占用的任务。
""")
    md("## 1　指定本次任务")
    py(f'''SEED = {seed}
GROUPS = "base"  # @param ["base", "paired", "all", "L0", "M", "C0", "O", "C1", "C2", "C3-10", "C3-20", "C3-30"] {{allow-input: true}}
PAIR_REVIEWED = False  # @param {{type:"boolean"}}
RECOVER_INTERRUPTED = False  # @param {{type:"boolean"}}
# base 是三个不需要高阶合成图的组。paired 是其余六组。也支持输入英文逗号分隔的组名。
# 仅在完成图像核查后勾选 PAIR_REVIEWED。旧运行时确已停止且有残留运行标志时才勾选 RECOVER_INTERRUPTED。
''')
    md("## 2　校验共享压缩包并解压到本机 SSD")
    py('''from pathlib import Path
import os, subprocess, sys, hashlib, shutil, tempfile, zipfile, torch
from google.colab import drive
if not torch.cuda.is_available():
    raise RuntimeError('本次会话未获得 GPU。可以稍后使用，或等另一份笔记本跑完再串行执行。')
subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,uuid','--format=csv'],check=True)
print(torch.__version__, torch.cuda.get_device_name(0))
if not Path('/content/drive/MyDrive').is_dir():
    drive.mount('/content/drive')
BASE=Path('/content/drive/MyDrive/Wafer_Completion_v3')
SRC=BASE/'__ARCHIVE__'
if not SRC.is_file():
    raise FileNotFoundError('请先放入共享包 '+str(SRC))
WORK=Path(tempfile.mkdtemp(prefix='ap6_',dir='/content'))
BUNDLE=WORK/'inputs.zip'
shutil.copyfile(SRC,BUNDLE)
if hashlib.sha256(BUNDLE.read_bytes()).hexdigest()!='__HASH__':
    raise ValueError('共享输入版本不符，检查两份笔记本及压缩包是否属于同一次发布。')
CODE=WORK/'app'
with zipfile.ZipFile(BUNDLE) as z:
    z.extractall(CODE)
DEST=BASE/'runs'
os.environ.update(WAFER_DRIVE_DIR=str(BASE),WAFER_CACHE_DIR=str(CODE/'inputs'),PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1')
print('输入已校验。正式产物目录',DEST)
'''.replace('__ARCHIVE__',arc).replace('__HASH__',hashcode))
    md("## 3　检查当前种子的任务、抽样清单和版本")
    py('''def command(execute=False):
    if SEED!=__SEED__:raise ValueError('请保留笔记本固定种子，另一颗种子用另一份笔记本。')
    cmd=[sys.executable,'-B','-u','train_lane.py','--seed',str(SEED),'--groups',GROUPS,'--output',str(DEST)]
    if PAIR_REVIEWED:cmd.append('--reviewed')
    if RECOVER_INTERRUPTED:cmd.append('--recover-interrupted')
    if execute:cmd.append('--execute')
    return cmd
subprocess.run(command(),cwd=CODE,check=True)
'''.replace('__SEED__',str(seed)))
    md("""## 4　开始这一路的训练
确认可用算力与存储后再勾选。默认关闭。每次正式运行先做一次独立短测速，随后从头初始化或恢复本组断点。模型每轮保存，判定采用低阶 AP6。断开后重新执行各单元，已完成的组核验通过后跳过。""")
    py('''START_TRAINING = False  # @param {type:"boolean"}
if START_TRAINING:
    DEST.mkdir(parents=True,exist_ok=True)
    subprocess.run(command(True),cwd=CODE,check=True)
else:
    print('未启动训练。确认设置后勾选 START_TRAINING 再运行此单元。')
''')
    for i,c in enumerate(cells):
        c['id']=f's{seed}cell{i:02d}';c['metadata']={'id':c['id']}
        if c['cell_type']=='code':compile(''.join(c['source']),'notebook cell','exec')
    return dict(cells=cells,nbformat=4,nbformat_minor=5,metadata=dict(accelerator='GPU',kernelspec=dict(name='python3',display_name='Python 3',language='python')))
def build():
    files={s:(K/s).read_bytes() for s in ('train_lane.py','schedule.py')}
    for name in ('__init__.py','dataset.py','losses.py','model.py','archive.py','augment.py','paths.py','evaluate.py'):
        files['src/'+name]=(R/'src'/name).read_bytes()
    for name in ('check.json','pairs.csv','draws.csv','alternatives.csv','aug.npz','low.npz'):
        files['inputs/'+name]=(K/'inputs'/name).read_bytes()
    files['inputs/budget.csv']=(B/'主实验登记.csv').read_bytes()
    info=dict(study='Completion_v3',manifest_seed=20261216,lanes=LANES,primary='low_AP6',files={k:digest(v) for k,v in files.items()})
    files['release.json']=encode(info)
    tag=digest(files['release.json'])[:16]
    archive=target/f'ap6_{tag}.zip'
    with zipfile.ZipFile(archive,'w') as z:
        for name,data in files.items():
            item=zipfile.ZipInfo(name,date_time=(2026,12,16,0,0,0))
            z.writestr(item,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=3)
    h=sha(archive)
    for seed in LANES:
        (target/f'AP6_{seed}.ipynb').write_bytes(encode(notebook(seed,h,archive.name)))
    with (target/'任务分配.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['笔记本','种子','阶段','阶段内顺序','组别','轮数','输出相对目录'])
        for seed in LANES:
            for phase in ('base','paired'):
                for i,arm in enumerate(lane(seed,phase),1):
                    w.writerow([f'AP6_{seed}.ipynb',seed,phase,i,arm,30,f'runs/{tag}/seed{seed}/{arm}'])
    (target/'版本校验.json').write_bytes(encode(dict(package=archive.name,sha256=h,run_version=tag,byte_count=archive.stat().st_size,
        notebooks={f.name:sha(f) for f in target.glob('*.ipynb')})))
    print('Release',archive.name,h,archive.stat().st_size)
if __name__=='__main__':build()
