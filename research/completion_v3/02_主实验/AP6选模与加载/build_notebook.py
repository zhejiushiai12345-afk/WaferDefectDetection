"""Build an independent, single-session Colab verifier with a pinned selection."""
import hashlib
import json
from pathlib import Path
import select_models as sm
import verify_selected as vs

HERE = Path(__file__).resolve().parent
selection_path = sm.TARGET / 'selection.json'
vs.read_plan(selection_path)
plan = selection_path.read_text(encoding='utf-8')
code = (HERE / 'verify_selected.py').read_text(encoding='utf-8')
vs.require("'''" not in plan + code, 'Unexpected quote delimiter')
cells = []


def add(kind, content):
    tag = 'replay' + str(len(cells))
    data = dict(id=tag, cell_type=kind, metadata={'id':tag}, source=content.splitlines(True))
    if kind == 'code':
        compile(content, tag, 'exec')
        data.update(execution_count=None, outputs=[])
    cells.append(data)


add('markdown', """# 低阶 AP6 · 18 份入选权重复跑
使用训练时的同一个 Google 账号。点击「运行时 → 全部运行」，按提示授权自己的 Google Drive。只需一个运行时，CPU 也可运行。无需运行原来的两个训练笔记本。

已从 540 份低阶验证预测中独立选出 18 轮。本次按固定清单从云盘加载这 18 份权重，逐份复跑 2,102 条低阶验证记录，比较 8 列原始输出和 6 类 AP 均值。保留原选轮。只在云盘另建 verification/e8bf285e4192e269 下的结果目录，不改 runs，不训练，不接触高阶开发集或测试集。
""")
add('code', """# 1. 连接存放训练结果的云端硬盘
from pathlib import Path
import hashlib, os, subprocess, sys, tempfile
from google.colab import drive
if not Path('/content/drive/MyDrive').is_dir():
    drive.mount('/content/drive')
base = Path('/content/drive/MyDrive/Wafer_Completion_v3')
if not (base / 'ap6_e8bf285e4192e269.zip').is_file() or not (base / 'runs/e8bf285e4192e269').is_dir():
    raise FileNotFoundError('请使用保存训练结果的 Google 账号挂载云端硬盘。')
work = Path(tempfile.mkdtemp(prefix='wafer_ap6_check_', dir='/content'))
print('已找到训练版本 e8bf285e4192e269')
""")
add('markdown', """## 2. 准备已选模型清单与复跑程序
下一格在 Colab 临时目录中还原清单和可读的 Python 源码。原训练代码从校验过的输入包内读取。
""")
body = "# 仅在运行时的临时目录中准备这两个文件\n"
for name, data in [('selection.json',plan), ('verify_selected.py',code)]:
    fingerprint = hashlib.sha256(data.encode()).hexdigest()
    body += f"data = r'''{data}'''.encode('utf-8')\n"
    body += f"if hashlib.sha256(data).hexdigest() != '{fingerprint}':\n    raise ValueError('文件校验失败 {name}')\n"
    body += f"(work / '{name}').write_bytes(data)\n"
add('code',body+"print('已核对复跑脚本和 18 份权重的清单。')\n")
add('markdown', """## 3. 加载权重并运行低阶验证
每一行代表一份已实际加载的模型。exact 表示原始输出逐位相同，close 表示在预定数值容差内，review 表示需要核对差异。未生成 summary.json 时请勿当成完整复跑。
""")
add('code', """result_root = base / 'verification' / 'e8bf285e4192e269'
subprocess.run([sys.executable, '-B', '-u', str(work/'verify_selected.py'),
                '--base', str(base), '--plan', str(work/'selection.json'),
                '--out', str(result_root), '--device', 'auto'],
               cwd=work, check=True)
""")
nb = dict(nbformat=4, nbformat_minor=5, cells=cells, metadata={
    'kernelspec':dict(name='python3',language='python',display_name='Python 3'),
    'colab':{'name':'AP6_Replay18.ipynb'}})
data=(json.dumps(nb,ensure_ascii=False,indent=1)+'\n').encode()
sm.commit_once(HERE/'AP6_Replay18.ipynb',data)
print('AP6_Replay18.ipynb',len(data),hashlib.sha256(data).hexdigest())
