# 混合型晶圆图缺陷识别系统｜SPEC v2.2

> 对应 PRD_v2.2.md｜10天、3人｜替代 SPEC v2.1  
> 状态：开发基准；D1冻结接口和划分，D2依据试跑冻结训练预算。以下工程默认值尚未经实测。

## 1. 架构及工程原则

Python / PyTorch / torchvision / NumPy / SciPy / scikit-learn / Plotly（统计图共用实现；Matplotlib仅作必要图像/静态导出备选） / Pandas / Streamlit / Git。D1核对Python、CUDA、torch与torchvision兼容版本并锁定依赖；支持CPU推理。不开发独立服务端。训练、评估与演示复用数据编码、模型构造、预测解码；Grad-CAM走独立梯度路径。全组共享一套训练/评估入口，不分别复制实现。

```text
MixedWM38 → 导入/校验 → standard.json (全类别)
                         ├ A1/A2 [A3/A4/A5] → 完整数据模型
                         └ comp_gen.json (低阶训练/验证；共用测试)
                              ├ B1 无增强
                              ├ B2 直接并集（二阶）
                              ├ B3 去噪并集（二阶）
                              └ [B4 Mixup / B5 CutMix]
                         → checkpoint / logits / 统一评估 / 图表
                         → predict + Grad-CAM + augment + 冻结指标 → WaferScope
```

## 2. 数据契约及两套划分（FR-01）

原计划书统计：MixedWM38 38,015张52×52晶圆图；1类正常、8类单缺陷、13类二混合、12类三混合、4类四混合。D1核验下载文件字段、维度、类别数、标签分布及重复情况，不将计划书统计当作已验证数据。

| 字段 | 类型/形状 | 约束 |
|---|---|---|
| wafer | ndarray (52,52)，整数 | 0=背景，1=合格晶粒，2=失效晶粒；有效晶粒非空 |
| sample_id | str | 原始样本稳定唯一标识 |
| fine_class | str | 原始38类中的合法精细类，由实际标签表映射 |
| y | float32 (8,) | 二值标签；固定顺序 C,D,EL,ER,L,NF,S,R |
| x | float32 (3,52,52) | Ch0=(wafer==0)，Ch1=(wafer==1)，Ch2=(wafer==2) |
| order | int | sum(y)，0–4 |
| logits | float32 (B,8) | 模型原始输出，训练不提前Sigmoid |

C=Center，D=Donut，EL=Edge-Loc，ER=Edge-Ring，L=Loc，NF=Near-full，S=Scratch，R=Random。正常标签全零；C+S为[1,0,0,0,0,0,1,0]。不得假定下载文件标签顺序；不插值、不做自然图片均值方差归一化。One-Hot每个位置三通道之和为1（常规真实和并集合成输入）。Mixup/CutMix属可选训练增强例外，见第6节。

### 2.1 Standard（Split A）

- 固定 split_seed=42，按38精细类约80/10/10分层划分；保存 `splits/standard.json`，含dataset指纹、seed、train_ids、val_ids、test_ids、类别及阶数统计。
- 导入时对规范化矩阵计算哈希，完全重复图作为同组分配，避免跨集合泄漏；重复图标签冲突须先解决或隔离并记录。分组导致比例偏差时如实记录。
- A组使用全类别train/val/test；测试集最终评估前封存，不用于调参、早停、阈值优化或合成质检。

### 2.2 Comp_gen（Split B）

从standard派生，不独立重划分。

| 集合 | 筛选规则 |
|---|---|
| train | standard.train中所有正常、单缺陷 + 各二混合精细类约25%固定子样本（默认，分层固定seed=42；记录实际数量） |
| val | standard.val中所有正常、单缺陷、二混合原始样本；无合成图 |
| test | 完整复用standard.test；另输出二/三/四混合子集及三四阶合并结果 |
| excluded_train/val | 所有未选二混合训练样本、三四混合训练/验证样本；不进入B组任何训练、初始化、调参、早停或阈值优化 |

`comp_gen.json`记录父划分指纹、低阶比例、选中/排除ID和统计。D1根据数据覆盖确认比例；如某二阶类样本极少，分层取样至少保留可行的一个训练样本并记录偏差。禁止B组读取A组训练权重或全数据统计量作为初始化/训练依据。A、B组独立随机初始化。

B组仅允许真实低阶与合成二阶（含可选软标签增强的非零标签支持集亦≤2）。三、四阶标签组合在B组train/val均未出现，因此是未见高阶组合泛化；二阶主要测低阶混合识别，并非全部未见。测试样本称“数据集原始样本”，不保证均来自真实产线。外部预训练与额外数据本轮不使用。

D1最小检查：train/val/test两两不相交；重复矩阵不跨集合；所有基本标签训练/验证覆盖情况、各阶测试数量、标签组合集合、B train/val无高阶；A/B test ID完全一致。遇到不满足条件先处理再训练，记录变更。

## 3. 模型、损失与训练预算（FR-02/03）

### 3.1 ResNet-18（P0）

Torchvision ResNet-18随机初始化，conv1=Conv2d(3,64,kernel_size=3,stride=1,padding=1)，maxpool=Identity，残差块不变，Global Average Pooling后 FC 512→8。特征空间尺寸约52→26→13→7。forward返回logits；推理 sigmoid，不使用softmax。

### 3.2 DC-Net（P1，独立于B组，D2–D5）

以原计划书参考文献[1]及作者公开实现为依据，优先用 `torchvision.ops.DeformConv2d` 构建可变形卷积及对应偏移预测分支，按参考结构实现多标签分解输出。偏移张量通道与kernel/offset groups一致；输入适配为三通道，输出统一8维logits。验证forward/backward、有限loss、保存/加载、少量样本试训练和Grad-CAM可用目标层。

实际实现需记录各层结构、输入编码、输出分解、训练策略与参考代码差异；未复现关键结构则称DC-Net-inspired/适配模型，不宣称严格复现。B组D1固定ResNet；DC-Net在D2–D5独立适配，D5未达到稳定训练门槛或资源不足即退出；不增加SE等无关模块追指标。不得因测试EMR不足更改网络。

### 3.3 损失与默认配置

BCE=`BCEWithLogitsLoss()`；Weighted BCE=`BCEWithLogitsLoss(pos_weight=w)`，其中默认w_j=min(15, sqrt(N_neg,j/N_pos,j))，均从当前实验原始train计算，B1–B5共享同一w（不纳入合成样本）。若某标签无正/负样本，先检查划分，不静默产生无限权重或零权重。权重平滑/上限在D2根据训练统计、短程试跑及对应验证集冻结，不做大规模搜索；各组记录实际权重向量。Focal Loss（P2）默认在标准划分ResNet-18上单独对照（若预先指定DC-Net，则与A3/A4对照），默认gamma=2，是否使用alpha需在运行前固定并记录，不能与额外权重混用而不说明。

| 参数 | 初值（D2按试跑冻结） |
|---|---|
| model init / seed | 随机初始化，seed=42；数据划分seed始终42 |
| optimizer / lr / weight decay | AdamW / 1e-3 / 1e-4 |
| batch size | 128，显存不足统一降64/32 |
| budget | 默认30个基准epoch等效步数；按实测统一缩减，不以未知GPU承诺耗时 |
| scheduler | 固定学习率；如采用调度须在对照组一致并预先冻结 |
| checkpoint | 自身验证集Macro-AP最大；平局取较早验证步（容差1e-8） |
| threshold | P0 raw统一0.5（>=为阳性）；另必做验证集逐类阈值和标签约束（第6节） |

对照实验使用固定优化步数预算而非不同早停时间。A1/A2共享A组预算与验证间隔；A3/A4（及A5）共享标准数据预算。B组以B1每个epoch的批次数为基准（ceil(N_B/batch_size)），B1随机遍历原始池；B2/B3每轮从原始+合成池无偏随机抽取相同数量样本（可跨轮覆盖），每轮统一步数、批量、验证间隔；可选B4/B5同预算。周期验证记录Macro-AP、Loss、Raw EMR及Macro-F1；保存最佳验证权重而不提前停止训练；遇非有限loss等故障可中止并登记。统一记录实际步数、样本数、学习率、随机种子、验证指标、GPU与耗时。A组与B组数据量不同，完整数据参照不作为严格等算力因果对照。

D2在实际GPU测量短程训练吞吐、显存与每次预计时长；先预留5次核心训练及失败重跑空间，B组D1固定ResNet+Weighted BCE，A2为同架构完整数据参照。DC-Net独立适配窗口D2–D5，不抢P0算力；D2记录Colab GPU型号、吞吐、显存、实际剩余CU及估计CU消耗。正式运行前固定训练预算和后处理协议。不可在看到测试指标后换架构。

## 4. 直接并集与去噪并集（FR-04）

### 4.1 共同采样规则

V=(wafer!=0)为有效晶圆区域，F=(wafer==2)为失效掩膜。仅使用comp_gen.train中单缺陷源图；从C,D,EL,ER,L,S选择两个不同类型，禁止C+D、EL+ER及NF/R参与混合；允许组合为数据集实际13种二阶类型（D1确认标签表，仅用于标签定义而非读取测试图）。这些是数据集/领域先验约束，不是普适物理定律。

按有效掩膜哈希和标签分桶，优先配对V_A==V_B的图。D2若严格匹配的训练源覆盖不足，可冻结兜底：IoU(V_A,V_B)≥0.98，公共有效区V=V_A∩V_B；若任一源的原始失效晶粒落在交集外则拒绝（尤其边缘类），不得重采样或插值。B2/B3使用相同公共有效区。尽量避免重复源对；B2/B3采用同一预生成配对清单、标签分布、合成数和seed。禁止验证/测试图作为任何增强源。若冻结兜底后仍缺少兼容源，记录覆盖不足，不再放宽规则。

### 4.2 合成定义

直接并集（B2）：F_mix=F_A OR F_B，标签y_mix=y_A OR y_B；在V外填0，V内非失效填1，失效填2。

去噪并集（B3）：分别对源图F使用8邻域连通域（`scipy.ndimage.label`，structure为3×3全1），默认仅删除面积=1的孤立失效点；D2依据训练源形貌与质检统计，可将最大删除连通域面积固定为2，Scratch源图仍跳过去噪；不允许依据测试指标切换。将清理后失效掩膜按位OR，标签与B2完全相同。仅修改有效晶圆区域中的1/2状态，不修改原背景。孤立点只是噪声近似，不保证所有被删除点均为噪声。

```python
# 规格伪代码；实际代码需校验来源、类别与数据类型
from scipy.ndimage import label
import numpy as np

def clean_mask(f, cls, max_area=1):
    if cls == 'S':
        return f.copy()
    cc, _ = label(f, structure=np.ones((3, 3), dtype=int))
    sizes = np.bincount(cc.ravel())
    return f & (sizes[cc] > max_area)

def make_union(a, b, ya, yb, cls_a, cls_b, denoise=False,
               allow_iou_fallback=False, max_area=1):
    va, vb = a != 0, b != 0
    valid = va & vb
    fa, fb = (a == 2), (b == 2)
    if not np.array_equal(va, vb):
        iou = valid.sum() / (va | vb).sum()
        if not allow_iou_fallback or iou < 0.98 or np.any((fa | fb) & ~valid):
            raise ValueError('Incompatible wafer masks')
    if denoise:
        fa, fb = clean_mask(fa, cls_a, max_area), clean_mask(fb, cls_b, max_area)
        if not fa.any() or not fb.any():
            raise ValueError('Denoising removed source defect')
    out = np.where(valid, 1, 0).astype(np.uint8)
    out[valid & (fa | fb)] = 2
    return out, np.logical_or(ya, yb).astype(np.float32)
```

### 4.3 离线数据量、质检与配对控制

默认目标合成量=round(0.25*N_B1)，按允许的二阶类别尽量均匀分配；D2仅依据训练源兼容性、可生成量与算力冻结，同时记录去噪面积及匹配模式。先确定共同候选配对，检查去噪后每张源掩膜仍有失效点、两种合成输出均合法且标签两位为1；如某源掩膜完全被另一源覆盖，或去噪后完全为空，优先换对。避免与B组原始训练矩阵或各自合成池重复；任何剔除对B2/B3同时生效，保证数量相同。不得读取测试图用于去重/质检选择。记录每类删除点数/比例、空源、有效区IoU、严格/兜底匹配覆盖率、两种增强输出相同的比例，不因无去噪效果而剔除合法配对。不能达到目标数量则共同使用可生成实际数量，报告原因；如无法生成有效配对，登记核心实验阻塞。

`synthetic/pairs.jsonl`含pair_id、source_id_a/b、label、mask_hash、mask_iou、match_mode、max_area、seed、deleted_pixels（B2失效而B3恢复的实际像素数）；B2/B3离线输出npz及共享清单，另记录每对删除像素数、两源有效缺陷保留/覆盖情况。展示训练源/直接并集/去噪并集示例，检查掩膜、形貌与标签；不以测试结果选择去噪参数。P0不做背景散点补偿、形态学闭开、在线合成或高阶合成。

## 5. 实验矩阵与评估契约（FR-05/06）

| ID | 模型 | 真实训练池 | 损失 | 增强 | 级别 |
|---|---|---|---|---|---|
| A1 | ResNet-18 | standard.train | BCE | 无 | P0 |
| A2 | ResNet-18 | standard.train | Weighted BCE | 无 | P0 |
| A3 | DC-Net | standard.train | BCE | 无 | P1 |
| A4 | DC-Net | standard.train | Weighted BCE | 无 | P1 |
| A5 | ResNet-18（或预先指定DC-Net） | standard.train | Focal Loss | 无 | P2 |
| B1 | ResNet-18（D1固定） | comp_gen.train | Weighted BCE | 无 | P0 |
| B2 | 同B1 | 同B1 | 同B1 | 直接并集二阶 | P0 |
| B3 | 同B1 | 同B1 | 同B1 | 去噪并集二阶 | P0 |
| B4 | 同B1 | 同B1 | 同B1 | Mixup | P1 |
| B5 | 同B1 | 同B1 | 同B1 | CutMix | P2 |

A使用standard.val；B使用comp_gen.val。所有模型共享standard.test及ID顺序。B2/B3固定共同源对、合成数据量与训练步数；B1/B2/B3共同原始训练池、类权重、初始化种子和验证/测试集。B2−B1衡量直接合成增强策略整体作用（不能单独排除样本分布/重复采样影响），B3−B2衡量配对去噪策略的增量作用。A2与B组的比较仅为完整数据性能参照。

### 5.1 统一指标

- Checkpoint选择：各基本类别AP使用验证集原始logits（或sigmoid得分），以同时具有正负例的类别的AP算术平均为Macro-AP；缺正/负例类别排除并记录有效类别数。若无有效类别则视为划分阻塞。所有对照统一规则，平局取较早验证步；固定最佳权重后仅拟合一次阈值。Macro-AP不保证EMR最优。
- EMR = mean(all(y_pred == y_true, axis=1))，8维完全匹配，不强制映射回38精细类。报告总体与按真值阶数0、1、2、3、4分组EMR，另列三四阶合并EMR；分组附n。
- 每类Precision、Recall、F1、正例support；Macro-F1为8类F1算术平均，固定标签顺序，zero_division=0并列出support。重点分析NF、R与总体Macro-F1；空分组写N/A（n=0）。
- 主要科研对比：A2−A1的Macro-F1/少数类F1与总体EMR；B2−B1、B3−B2、B3−B1的三阶、四阶、三四阶合并EMR（百分点差），并展示正常、单、二阶性能变化；不省略负结果。
- 文献93.20%（DC-Net）与98.66%（A2CNN）为原计划书引用值；报告前核对原始指标、测试划分及是否使用后处理，不把文献分数视为同协议的直接对照。

### 5.2 输出与复现

每次运行 `results/<id>/seed<seed>/<run_id>/`（唯一run_id，不覆盖旧运行）：best.pth、metadata.json、config.json、train_log.csv、metrics.csv（实验、split、variant、group、n、emr、macro_f1）、per_class.csv（precision/recall/f1/support）、predictions.csv（split、sample_id、真值、logits、sigmoid得分、三种解码标签），val与test分别保存，thresholds.json记录逐类阈值及拟合协议、运行耗时与权重路径。所有权重、阈值与指标同目录，禁止扁平权重别名。D6测试前锁定正式run清单（仅基于验证与技术状态）；统一测试后C发布 `results/frozen_registry.json`，唯一映射正式实验ID、各seed的相对run路径、demo_seed及状态，供前端与汇总读取，禁止扫描目录猜测版本。默认demo_seed=42；仅技术失败时按43、44顺序选已完成run并登记，不按测试性能择优。失败run保留但不列为正式有效结果。示例：`{"version":"2.2","models":{"B3":{"demo_seed":42,"runs":{"42":"B3/seed42/run001"}}}}`。路径相对于results，缺失实验明确标记，不读取未登记运行。汇总标准实验表、泛化实验表、分阶EMR柱状图、逐类F1图、合成示例图及成功/失败案例。所有图从保存结果自动生成，不手工改数字。统计图统一共用Plotly绘图函数（分阶EMR、逐类F1、解码比较与多seed误差棒）；报告复用静态导出，D2试验导出依赖，若不可靠则统一改用Matplotlib统计图方案，不维护两套同款图。

单种子为初步证据；P1在资源允许时对B1/B2/B3配对追加seed=43/44共6次，固定划分、合成配对清单及数据池不变，仅改变训练随机种子，报告均值/样本标准差、实际种子及样本量。扩展前登记，若不能完成三组配对则如实报告实际覆盖，不将不配对的均值差当作严格消融，不以三次试验直接宣称统计显著性。所有实验含失败/中止都登记，不能按测试结果择优删除。

## 6. 可选增强与必做解码（FR-10/11）

B4/B5只在P0训练预算与交付有保障后运行。为保持未见高阶定义，只在同一有效晶圆掩膜、标签逻辑或为合法正常/单/二阶的低阶训练样本间混合；不允许NF/R与其他类共现。不额外读取验证/测试图。Mixup默认lambda~Beta(0.4,0.4)，在One-Hot张量与8维标签作线性插值；CutMix默认Beta(1,1)采样矩形，在有效区域内替换并按实际有效晶粒面积比例混合标签。两者为传统软标签训练基线，可能改变离散状态/缺陷形貌，标签语义限制写入报告，不作为物理合成数据。固定配对种子，额外增强样本目标数与B2/B3相同，保持步数一致；不足时记录差异，不宣称完全等量。可选等量重复真实样本实验须预注册配置；不作为新增P0。

P0解码：p=sigmoid(logits)，pred=(p>=0.5)，保留原始标签输出。P0：从各组自身验证集保存logits，逐类在候选 {0.01,0.025} ∪ [0.05,0.95]（步长0.025，含端点）∪ {0.96,0.97,0.98,0.99} ∪ {w_j/(1+w_j)} 中选择该类F1最高阈值（BCE取w=1；Focal等非Weighted BCE不加权重候选；仅保留0<t<1的有效候选），平局取最接近0.5，再取较小值；缺乏正例或负例时沿用0.5。不得利用测试集搜索阈值。

P0标签约束：从阈值解码激活标签中，先计算各激活标签决策余量 m_j=logit_j−log(t_j/(1−t_j))，C/D与EL/ER各保留余量较大者（平局按固定标签顺序）；若NF/R与其他类共现（含NF+R），若剩余激活标签中最大余量属于NF或R则仅保留该类，否则移除NF/R。此余量规则为预先冻结的启发式，不代表概率校准；不使用测试集优化规则。此规则仅反映MixedWM38允许共现先验，不保证现实工艺中互斥；不强制所有输出都落入38类。保存并分别评估 raw@0.5、val_threshold、val_threshold+constraint 三套结果；不因后处理提升而修改主实验原始指标。无需重训。逐类F1优化不保证EMR提升；B组阈值只由低阶验证集选择，未见高阶效果可能下降。冻结后按统一协议报告所有模式，不选择测试表现最好的模式替换主指标。

## 7. 推理、Grad-CAM与演示（FR-07/08）

### 7.1 共享推理接口

`predict(wafer, checkpoint, decode_mode='raw') -> {scores, raw_labels, labels, order, model_id}`。复用encode和build_model，eval模式、inference_mode/no_grad、sigmoid；推理必须校验arch、input_shape、label_order、thresholds、实验ID及state_dict结构；loss、配置版本、split指纹等溯源字段保留在运行元数据中，不作为非关键UI加载阻塞条件。只加载项目自生成可信权重，优先保存state_dict。缺失/不兼容模型不允许推理。

上传P0为单张.npy（allow_pickle=False、≤1MB、52×52、有限整数、仅0/1/2、有效晶粒非空），非法文件报具体错误，不自动缩放、转换任意图片。本轮不做CSV上传。内置案例来自冻结test ID列表，可显示真值；外部上传不虚构真值。得分为未校准sigmoid输出，不能宣称可靠诊断概率。

### 7.2 多标签Grad-CAM（至少主演示模型）

以ResNet-18 `layer4[-1]` 为默认目标层（记录实际层名）。单张输入，eval模式但启用梯度，针对选定类别的原始logit求梯度；对空间维度做平均得通道权重，计算ReLU(加权特征图和)，归一化并双线性上采样至52×52；仅展示有效晶圆区域。梯度/热图为零时显示提示，不伪造热点；移除hooks及清理梯度。Grad-CAM不在inference_mode中执行。DC-Net若加入演示，单独确认目标层可回传；未适配时UI说明该模型暂无热图，不显示其他模型热图冒充。全零预测默认不显示热图，可选手动查看候选标签并明确非阳性预测。热图是模型关注区域，不是逐晶粒定位或根因证明。

### 7.3 WaferScope 多页面展示（FR-07/08/12/13/14）

采用Streamlit导航（页面或侧边栏按需执行）、共用Plotly统计图、NumPy图像渲染，统一0灰背景、1蓝合格、2红失效。CPU运行，主题配置与少量CSS；三个P0页面，公共导航附紧凑项目信息，无独立总览。页面可用模拟接口开发，但最终只读真实权重、训练源和冻结指标。

1. 智能诊断（P0）：支持单模型详细得分及A2/B1/B2/B3同屏预测；可选已完成DC-Net。预置案例（目标8个，覆盖0–4阶及Scratch/NF）与.npy上传；仅有真实标签时分别显示TP、FN、FP以及EMR是否完全匹配。支持三种解码模式切换，原始得分不随解码变化。B3默认主演示模型，按其当前预测阳性标签逐类计算并平铺Grad-CAM；未适配模型显示无热图，不跨模型冒用。可手动探索其他标签但标注非阳性。仅经索引验证的三/四阶数据集案例显示B组训练未见标记。P1同一图、同一指定类别、同一ResNet目标层、插值和颜色规则下并排B1/B3 CAM（可加A2），包括未检出类别的logit；分别归一化只比较空间分布，不比较绝对强度，不预设B3优于B1。
2. 增强实验室（P0）：由B负责。按缺陷类别筛选训练源，预置3–5组典型配对（含有删点、Scratch保护、边缘类、零删点及非法组合示例；按实际可用性），支持从pairs.jsonl中deleted_pixels>0的合法配对随机选样；空池提示并允许选择合法零删点配对。非法组合可演示拦截。任意源ID搜索与任意组合为P1。调用augment共享合法性与冻结参数；失败显示原因。展示源图A、源图B、直接并集与去噪并集，实际差异掩膜=(B2==2)&(B3==1)，在B3上亮黄色#FFC107叠层/深色边框突出真实差异点，附图例、删除数，局部放大（P1）；不改变0/1/2矩阵。显示源图ID、IoU、原始/合成失效数、差异数、构造标签及Scratch保护状态（跳过该源去噪，不保证形貌全保留）。本页按钮调用predict对B1/B3进行同图推理，并支持下载.npy，不跨页传递。构造标签不称真实标签，合成推理不计入泛化证据；禁止把交互合成写回冻结训练池。可选Mixup已完成才显示其软标签/连续张量表示，不伪装成离散晶圆图。
3. 实验评估中心（P0）：通过frozen_registry.json读取冻结metrics.csv、per_class.csv及逐样本预测；按实验、解码模式和阶数筛选，展示0–4阶及3+4合并EMR/n、NF/R及其他类P/R/F1/support、总体Macro-F1、后处理差异、代表性失败案例。配对多seed若完成则展示均值±样本标准差及种子数；空组/缺项明确N/A，不填充虚假值。
公共导航显示实际数据规模、缺陷标签数和已完成实验状态，P1视觉精修不得阻塞三个核心页面。

模型使用`st.cache_resource`、冻结结果使用`st.cache_data`；缓存键包含实际权重/run标识和样本指纹，热图额外包含类别索引；解码模式切换重新解码，避免不必要的前向与梯度。推理/合成/CAM按按钮或页面触发，不默认运行所有模型。缺文件、非法输入、无热图、空组均有清楚提示。D9在答辩电脑断网条件验收。

工艺提示以静态字典实现（待报告作者核查领域依据，非推断实际根因）：

| 标签 | 潜在工艺排查方向（示例） |
|---|---|
| C | 旋涂均匀性、热处理温场、中心区域工艺条件 |
| D | 径向工艺均匀性、抛光或热处理径向分布 |
| EL | 局部边缘处理、夹持或搬运异常 |
| ER | CMP载具/背压、边缘工艺均匀性 |
| L | 局部污染、颗粒、局部工艺异常 |
| NF | 全局工艺失效、测试条件或设备异常 |
| S | 搬运、机械接触、夹持及表面擦伤 |
| R | 随机颗粒污染、随机工艺或测试异常 |

混合缺陷按标签拼接提示；全零显示未检出已知缺陷。上表C/ER/S方向源于原计划书，其余为待核实的工程排查假设；界面与报告须明确不是因果诊断，不能将形貌直接等同于某道工艺。

## 8. 模块接口与目录（FR-09）

| 模块 | 统一接口（待实现） | 负责人 |
|---|---|---|
| dataset.py | load_data(path), encode(wafer), make_splits(seed) → 样本、张量、固定索引 | 成员1 |
| model.py | build_model(arch) → nn.Module；forward(x) → logits[B,8] | 成员1 |
| losses.py | build_loss(name, pos_weight, config) → loss callable | 成员1 |
| train.py | train(config) → checkpoint、日志 | 成员1（成员2复用） |
| augment.py | build_pairs(train_ids, config), union_mix(pair, denoise) → 合成矩阵/标签/清单 | 成员2 |
| evaluate.py | evaluate(checkpoint, split, decode_mode) → 指标、逐样本结果 | 成员3 |
| predict.py | predict(wafer, checkpoint, decode_mode) → 见7.1 | 成员3 |
| explain.py | gradcam(wafer, checkpoint, class_index) → heatmap[52,52] | 成员3 |
| app.py / ui/ | Streamlit导航、diagnosis/synthesis_lab/analytics；调用predict/explain/augment/冻结注册表 | 成员3负责导航/诊断/看板及集成；成员2负责synthesis_lab |

```text
WaferDefectDetection/
  data/                  # 原始/规范化数据（大文件不进Git）
  splits/                # standard.json, comp_gen.json
  synthetic/             # pairs.jsonl, B2.npz, B3.npz
  src/                   # dataset/model/losses/train/augment/evaluate/predict/explain.py
  configs/               # A1.json, A2.json, B1.json, B2.json, B3.json; 可选配置
  run_queue.json         # 审核后的运行队列（experiment、seed、指定Git commit）
  results/               # frozen_registry.json；<id>/seed<seed>/<run_id>/best.pth及同目录结果
  tests/                 # 最小自动化测试
  docs/                  # PRD.md, SPEC.md, 实验记录、报告、PPT
  app.py
  ui/                    # diagnosis.py, synthesis_lab.py, analytics.py；共享统计绘图函数
  assets/                # demo_cases.json, defect_knowledge.json
  .streamlit/config.toml # 主题
  requirements.txt
  README.md
```

Colab执行：GitHub保存代码/配置/索引，Drive保存原始数据、合成池、权重、日志与结果；训练前复制数据至 /content 本地缓存，周期性将best.pth、日志及对应验证预测同步至Drive（最佳权重更新或每个验证周期，避免仅训练结束保存；原子写入或临时文件校验后替换）。P0不要求last.pth或精确随机状态恢复，短运行失败可新建run重跑并登记；P1长运行可实现普通epoch级恢复，保存模型/优化器/调度器及AMP（如有）和epoch，不承诺逐步精确复现。A维护run_queue.json并提供一键批跑入口，A/B提交配置，Pro账号持有人审核后在固定commit串行执行，B可用本人独立GPU；不共享账户凭据。C统一发布冻结注册表。运行记录包含git commit、GPU、耗时、估计/实际CU（可获取时）。

配置至少记录 experiment_id、arch、loss、split_path、seed、augmentation、synthetic_path/ratio、batch_size、lr、weight_decay、max_steps、eval_interval、threshold、weight_rule、weight_cap、decode_protocol、match_mode、max_area、output_dir。各组只修改预先规定的实验变量；固定数据版本、代码提交号、权重与指标对应关系。

建议CLI契约（尚未实现，D1确认后统一使用）：

```bash
python -m src.dataset --data data/raw.npz --seed 42
python -m src.augment --split splits/comp_gen.json --ratio 0.25 --seed 42
python -m src.train --config configs/A1.json
python -m src.train --config configs/A2.json
python -m src.train --config configs/B1.json
python -m src.train --config configs/B2.json
python -m src.train --config configs/B3.json
python -m src.evaluate --config configs/A1.json --split test
# A2/B1/B2/B3重复同一评估入口，汇总结果后运行演示
streamlit run app.py
```

raw.npz是拟定规范化文件名，非已确认的原始下载格式。README写明原始数据来源、导入/标签映射、依赖安装、训练、评估、演示和权重位置。P0模型配置及命令必须实际验证；可选实验未完成应标记，不提供伪造权重。

## 9. 最小验收测试与冻结机制

| 测试 | 必须通过的检查 |
|---|---|
| UT-01 数据 | shape/取值/One-Hot/标签顺序正确；重复图不跨集合；A/B test相同；B train/val不存在高阶 |
| UT-02 合成 | 并集与标签OR正确；严格匹配及IoU兜底/失效点丢失拒绝；非法组合、非训练来源拒绝；冻结去噪参数与Scratch保护正确 |
| UT-03 配对消融 | B2/B3 pair_id、标签、样本量一致，源图可追踪；无非训练来源；去噪后非空 |
| UT-04 模型 | [B,8]有限logits，短程前反向可用，保存/加载输出一致；B组架构和类权重一致 |
| UT-05 指标 | 手工构造全对、部分错、全零标签、空分组样本；EMR/F1/支持数符合定义；必测互斥、平局、缺正/负例及阈值规则 |
| UT-06 实验 | 五组配置/权重/日志/测试ID齐全；B1–B3预算一致；汇总表可由原始预测重新生成 |
| UT-07 演示 | 正常/单/混合及合法上传真实推理；非法文件/缺权重明确报错；多模型同屏、三种解码、多标签热图、合成合法/非法配对、看板数值对应冻结结果；无预测则不伪造热图 |
| UT-08 复现 | 另一成员按README运行评估和演示；至少验证首个短程训练入口，记录版本和硬件 |

UT-01至05保留轻量自动化检查（含模型前后向/保存加载），UT-06至08以脚本输出和人工端到端验收为主。D1：数据、标签、划分、B组ResNet架构、输入输出、模块接口冻结。D2：最小闭环，根据实际试跑冻结合成规模、匹配与去噪规则、权重及训练预算、优化器、验证频率；DC-Net独立至D5。D5：目标完成P0训练及验证表图、三个核心页面骨架独立可运行；未完成即取消P1/P2，不查看测试指标。D6测试前：完成训练收尾，锁定全部正式run、权重、阈值及协议；统一测试后发布冻结注册表，晚间封存。仅经记录的评估程序Bug修复允许按相同协议重新评估，不得改权重/阈值追分。D7–8：报告、PPT、演示、复现；D9：验收与录屏；D10：只修阻塞问题。正式训练开始后若必须更改共同预算，记录原因并对受影响的对照组统一重跑，不能只挑一组修改。测试集结果不得作为任何切换研究设定的触发条件。未通过验收项标记缺失或降级，不编造结论。

## 10. 参考依据与变更说明

依据原项目计划书中的文献编号：[1] Wang等，Deformable convolutional networks for efficient mixed-type wafer defect pattern recognition，IEEE TSM，2020；[2] Batool等，An attention-augmented convolutional neural network with focal loss for mixed-type wafer defect classification，IEEE Access，2023；[3] Yu，UnionMixup and max-min-saliency mixup for mixed-type defect recognition of wafer bin maps，IEICE Electronics Express，2024；[4] He等，Deep residual learning for image recognition，CVPR，2016；[5] Dai等，Deformable convolutional networks，ICCV，2017。本文献条目与指标沿用计划书，最终报告前核实原文；不宣称联集合成思想为首次提出。

相对v2.1：保持实验矩阵、合成与配对协议；新增Macro-AP模型选择、扩展阈值网格及余量解码、唯一run目录和冻结注册表；明确D5验证/D6测试、单账号操作协议；精简恢复、统计绘图及跨页状态，三核心页面分工和展示细节优化。依据review_report_v2.1.md和审查讨论。25%真实二混合比例及25%合成量沿用默认值，D1–D2确认；权重上限15、IoU 0.98及去噪面积1/2为工程候选规则而非实测最优。当前Colab实际剩余CU、GPU、数据字段、训练耗时尚待核实。原立项书未改写。
