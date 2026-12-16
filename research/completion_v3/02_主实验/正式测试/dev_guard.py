"""Extra process-local guard for development runs. Install before importing any project loader."""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT/'04_数据与模型/Completion_v3/e8bf285e4192e269'
OUTPUT = BASE/'开发预检'


def allowed(path,writing=False):
    p=Path(path).resolve()
    if p.name.lower() in {'raw.npz','standard.json','comp_gen.json','wafer_map_datasets.npz'}:
        return False
    if p.is_relative_to(OUTPUT):
        return True
    if not p.is_relative_to(ROOT):
        return p.drive.lower()!='g:'
    if writing:
        return False
    if p.suffix.lower() in {'.py','.pyc'}:
        return any(p.is_relative_to(d) for d in [HERE,HERE.parent/'AP6选模与加载',
                                                 ROOT/'03_代码与复现/WaferDefectDetection/src'])
    return (p.is_relative_to(BASE/'AP6') or p.is_relative_to(BASE/'低阶EMR选模对照/20261216T095237Z')
            or p.is_relative_to(ROOT/'01_研究主线/正式测试实施方案_20261216')
            or p.is_relative_to(ROOT/'01_研究主线/阶段小结与证据_20261216')
            or p==HERE.parent/'Colab并行训练/inputs/low.npz'
            or p==HERE.parent/'Colab并行训练/交付/ap6_e8bf285e4192e269.zip')


def install():
    sys.dont_write_bytecode=True
    os.environ['CUDA_VISIBLE_DEVICES']=''
    opened=set()
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes)):
            p=Path(os.fsdecode(args[0]))
            flags=args[2] or 0
            writing=bool(flags & (os.O_CREAT|os.O_WRONLY|os.O_RDWR|os.O_TRUNC))
            if not allowed(p,writing):
                raise PermissionError(f'开发预检拒绝访问 {p}')
            if not writing and p.is_absolute() and p.is_relative_to(ROOT) and not p.is_relative_to(OUTPUT):
                opened.add(p.relative_to(ROOT).as_posix())
    sys.addaudithook(audit)
    return opened
