"""Render a portable, self-contained report from verified outputs."""
import json
import sys
from pathlib import Path
from infer_dev import DEST, ARMS, VERSION, file_sha, dump, require
from score_dev import export, LEVELS, unit_tests, write_once

HERE = Path(__file__).resolve().parent


def build(folder):
    unit_tests()
    means, rows = export(folder)
    # Keep full precision for paired differences, round only in the UI.
    table = {arm: {} for arm in ARMS}
    for item in rows + means:
        item = item.copy()
        arm = item.pop('arm')
        key = str(item.pop('seed', 'avg'))
        order = LEVELS.index(item.pop('level'))
        table[arm].setdefault(key, {})[order] = item
    for arm in ARMS:
        for seed in ['42', '43', 'avg']:
            require(set(table[arm][seed]) == {0,1,2}, 'Missing result')
    page = (HERE / 'report.template.html').read_text(encoding='utf-8')
    page = page.replace('%%DATA%%', json.dumps(table, ensure_ascii=False, allow_nan=False))
    page = page.replace('%%RELEASE%%', VERSION).replace('%%RUN%%', folder.name)
    write_once(folder / '高阶评价.html', page.encode('utf-8'))
    for arm in ARMS:
        print(arm.ljust(6), ' '.join(f"{q['emr']:7.3f}" for q in table[arm]['avg'].values()))
    print('C3-20 minus each control, pp')
    for arm in ['L0', 'M', 'C0', 'O', 'C1', 'C2']:
        for s in ['42','43','avg']:
            a, b = table['C3-20'][s], table[arm][s]
            print(arm, s, *(f"{a[k]['emr']-b[k]['emr']:+.3f}" for k in range(3)))
    info = dict(scripts={n:file_sha(HERE/n) for n in ('infer_dev.py', 'score_dev.py',
                                                        'make_report.py', 'report.template.html')},
                artifacts={p.name:file_sha(p) for p in sorted(folder.iterdir())
                           if p.suffix in ('.csv','.html') or p.name == 'complete.json'},
                independent_checks=['per-image raw threshold', 'EMR', 'sample Jaccard', 'FP/FN',
                                    '16 equal-sized combinations per seed and method',
                                    '18 AP6 checkpoint identities', 'validation ID and matrix integrity'])
    write_once(folder / 'report.json', json.dumps(info, ensure_ascii=False, indent=2).encode('utf8'))


if __name__ == '__main__':
    build(DEST / '高阶开发评价' / sys.argv[1])
