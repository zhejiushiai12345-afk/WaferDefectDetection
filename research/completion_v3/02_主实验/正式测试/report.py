"""Readable tables are generated from counts. CSV files retain unrounded values."""
from decimal import Decimal, ROUND_HALF_UP

from protocol import ARMS, LEVELS, RULES


def fmt(value, signed=False):
    n = Decimal(str(value)).quantize(Decimal('0.01'),rounding=ROUND_HALF_UP)
    return f'{n:+.2f}' if signed else f'{n:.2f}'


def interpretation(results):
    """Per-order, rule-limited statements; never select a model from the output."""
    by_key={(r,a,b,k):(x,z,m,lo,hi) for r,a,b,k,_,x,z,m,lo,hi in results['intervals']}
    lines=[]
    for k in ('三阶','四阶'):
        x,z,m,_,_=by_key['AP6','C3-20','L0',k]
        em=by_key['EMR','C3-20','L0',k]
        tests=[row for row in results['tests'] if row[4]==k]
        if min(x,z)>0:
            direction='两个种子均提高'
        elif x*z<0:
            direction='两个种子方向相反'
        elif max(x,z)<0:
            direction='两个种子均下降'
        else:
            direction='至少一个种子持平'
        evidence='、'.join(f'{row[5]} {row[-1]}' for row in tests)
        sensitivity='。换用 EMR 选轮后存在方向反转' if any(p*q<0 for p,q in zip((x,z,m),em[:3])) else ''
        lines.append(f'- **{k}**　C3-20 相对 L0 的平均差为 {fmt(m,True)} 个百分点，'
                     f'{direction}。校正后各项为 {evidence}{sensitivity}。')
    benefit=[]
    for k in ('三阶','四阶'):
        x,z,m,lo,hi=by_key['AP6','C3-20','O',k]
        if min(x,z,m,lo)>0:
            benefit.append(k)
    lines.append('- **局部移植**　'+('、'.join(benefit)+'符合两个种子均提高且区间下限为正的条件。'
                              if benefit else '两阶均未满足方向与区间条件。')+
                 '此项使用配对区间，未增加正式检验。')
    for g in ['C3-20','O']:
        row=next(t for t in results['means'][False] if t[:3]==['AP6',g,'低阶'])
        lines.append(f'- **{g} 低阶**　相对 L0 的均差为 {fmt(row[10],True)} 个百分点，'
                     f'两次合计净变化 {row[9]:+d} 次。警戒判定为{row[11]}。')
    return lines


def report(idx,results):
    dev = idx.development
    title = '开发集预检' if dev else '库内留出测试'
    lines = ['# 晶圆缺陷研究 · '+title,'']
    if dev:
        lines += ['> **开发集复算，未访问测试集。** 从 36 份归档预测复算。低阶按原 2,102 条计分。'
                  '三阶、四阶分别有 1,200、400 张唯一图。原始记录附录的 100 条高阶重复项由映射还原，'
                  '没有对这些重复项另做推理。下列统计用于检查程序。','']
    else:
        lines += ['> **新版方案的库内留出测试。** 历史研究已使用这批数据。正文分阶评价唯一图，'
                  '全部原始记录另见附录。结论限于本次数据、两个种子和所用训练条件。','']
    lines += ['统一按 0.5 判定八个标签。表内全对率用百分数，差值用百分点。'
              '仅对同一规则下低阶双种子均值相对 L0 下降超过 1 个百分点的组标记警戒。','']
    for r in RULES:
        lines += ['## '+('AP6 主分析' if r=='AP6' else '低阶 EMR 选轮的探索对照'),'',
                  '每格依次为种子 42、种子 43、双种子均值。','',
                  '| 组别 | 低阶 | 三阶 | 四阶 | 低阶对 L0 | 警戒 |',
                  '| --- | ---: | ---: | ---: | ---: | --- |']
        rows = {(v[1],v[2]):v for v in results['means'][False] if v[0]==r}
        for g in ARMS:
            low = rows[g,'低阶']
            fields = [' / '.join(fmt(z) for z in rows[g,k][6:9]) for k in LEVELS]
            lines.append('| '+' | '.join([g,*fields,fmt(low[10],True),low[11]])+' |')
        lines.append('')
    lines += ['## '+('开发数据上的判读示例' if dev else '按实施方案分阶判读'),'',
              *interpretation(results),'']
    lines += ['## 主要比较的分层配对区间','',
              '10,000 次重抽样。前组减后组，两个种子共享同一批图片。95% 区间描述固定训练下的图片抽样变化。'
              '不能据此认定某一合成比例普遍最优。','',
              '| 选轮 | 前组减后组 | 阶数 | 42 | 43 | 平均差 | 95% 区间 |',
              '| --- | --- | --- | ---: | ---: | ---: | --- |']
    for r,a,b,k,_,x,z,m,lo,hi in results['intervals']:
        lines.append(f'| {r} | {a} 减 {b} | {k} | {fmt(x,True)} | {fmt(z,True)} | '
                     f'{fmt(m,True)} | {fmt(lo,True)} 至 {fmt(hi,True)} |')
    lines += ['','## AP6 下 C3-20 与 L0 的四项配对检验','',
              '| 编号 | 阶数 | 种子 | 纠正 | 新增错误 | 净增 | 双侧 p | Holm 校正 p | 判定 |',
              '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |']
    for n,_,_,_,k,seed,_,_,_,b,c,gain,_,p,adj,decision in results['tests']:
        lines.append(f'| {n} | {k} | {seed} | {b} | {c} | {gain:+d} | {p:.5g} | {adj:.5g} | {decision} |')
    lines += ['','四项统一校正，按 0.05 判断。逐阶、逐种子解释，不投票。其余对照不加入该检验族。','',
              '## 复核入口','',
              '[两种子汇总](主表双种子.csv) · [分阶指标](主表逐模型.csv) · [16 种组合](16组合.csv) · '
              '[未去重附录](原始记录附录双种子.csv) · [组间配对](组间配对.csv) · '
              '[选轮配对](选轮配对.csv) · [区间](双种子差值区间.csv) · [四项检验](四项检验.csv)','',
              '选轮配对以 EMR 减 AP6。低阶只报总体。每百图漏报和误报的单位为标签数。'
              '实际统计以 CSV 的未舍入值为准。','']
    return '\n'.join(lines).encode('utf-8')
