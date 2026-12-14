"""Page 3 — Frozen Experiment Evaluation Center (Module C, SPEC v2.2 §7.3.3)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src import DECODE_MODES, LABEL_ORDER
from src.archive import read_predictions
from src.dataset import label_to_fine_class
from src.paths import archive_index, resolve_data_path
from ui.charts import make_wafer_figure, plot_decode_comparison, plot_order_emr, plot_per_class_f1
from ui.registry import (
    get_current_registry,
    get_registered_tables_signature,
    load_registered_tables,
    load_reviewed_split,
    try_load_corpus,
)


def _aggregate_multiseed(df: pd.DataFrame, group_cols: list[str], value_cols: list[str]) -> pd.DataFrame:
    """Compute sample mean & std when multiple paired seeds are registered."""
    records = []
    for keys, sub in df.groupby(group_cols, dropna=False):
        key_tuple = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_cols, key_tuple))
        row["num_seeds"] = int(sub["seed"].nunique())
        if "n" in sub.columns:
            row["n"] = int(sub["n"].iloc[0])
        if "support" in sub.columns:
            row["support"] = int(sub["support"].iloc[0])
        for col in value_cols:
            vals = sub[col].dropna().to_numpy(dtype=float)
            if len(vals) == 0:
                row[col] = None
                row[f"{col}_std"] = None
                row[f"{col}_display"] = "N/A"
            elif len(vals) == 1:
                row[col] = float(vals[0])
                row[f"{col}_std"] = None
                row[f"{col}_display"] = f"{vals[0]:.4f}"
            else:
                mean_v = float(np.mean(vals))
                std_v = float(np.std(vals, ddof=1))
                row[col] = mean_v
                row[f"{col}_std"] = std_v
                row[f"{col}_display"] = f"{mean_v:.4f} ± {std_v:.4f} (k={len(vals)})"
        records.append(row)
    return pd.DataFrame(records)


def render_analytics_page() -> None:
    hdr_col, btn_col = st.columns([5, 1])
    with hdr_col:
        st.subheader("实验评估中心（冻结指标看板、解码对比与失败案例）")
    with btn_col:
        if st.button("刷新实验结果", help="清除数据表缓存并重新读取已登记指标 CSV"):
            st.cache_data.clear()
            st.rerun()
    registry = get_current_registry()

    if not registry.get("models"):
        st.info(
            "当前 `results/frozen_registry.json` 状态为 `"
            + str(registry.get("status", "unfrozen"))
            + "`，尚无已冻结实验结果（严禁扫描目录猜测运行版本或填充模拟数字）。\n\n"
            "在 Colab 完成训练并于统一评估后写入 `results/frozen_registry.json`，本页将自动呈现全部正式表格、分阶柱状图与失败案例。"
        )
        return

    metrics_df, per_class_df = load_registered_tables(
        json.dumps(registry, sort_keys=True),
        file_sig=get_registered_tables_signature(registry),
    )
    for issue in metrics_df.attrs.get("issues", []):
        st.warning(issue)
    if metrics_df.empty:
        st.warning("已登记的模型目录中尚未找到 `metrics.csv` 评估文件。")
        return

    avail_splits = sorted(metrics_df["split"].unique().tolist())
    reg_status = str(registry.get("status", "")).strip().lower()
    if reg_status != "frozen":
        avail_splits = [s for s in avail_splits if s != "test"]
        st.info(
            f"当前注册表状态为 `{reg_status or 'unfrozen'}`，测试集结果在统一评估并发布 `status=frozen` 前保持封存。"
        )
        if not avail_splits:
            st.warning("当前尚无可供展示的验证集评估文件。")
            return
    default_split_idx = avail_splits.index("test") if "test" in avail_splits else 0

    f1, f2, f3 = st.columns([1, 2, 2])
    with f1:
        sel_split = st.selectbox("评估集合", avail_splits, index=default_split_idx)
    with f2:
        variants = set(metrics_df.loc[metrics_df["split"] == sel_split, "variant"])
        sel_variant = st.selectbox("主展示解码模式", [m for m in DECODE_MODES if m in variants], index=0)
    with f3:
        all_exps = sorted(metrics_df["experiment"].unique().tolist())
        sel_exps = st.multiselect("筛选实验组", all_exps, default=all_exps)

    m_sub = metrics_df[(metrics_df["split"] == sel_split) & (metrics_df["experiment"].isin(sel_exps))].copy()
    if m_sub.empty:
        st.warning("当前筛选条件下无评估记录。")
        return

    selected = m_sub[m_sub["variant"] == sel_variant]
    if selected.empty:
        st.warning("所选解码模式暂无可用结果。")
        return
    pc_sub = pd.DataFrame()
    if not per_class_df.empty:
        pc_sub = per_class_df[
            (per_class_df["split"] == sel_split) & (per_class_df["variant"] == sel_variant)
        ].merge(selected[["experiment", "seed"]].drop_duplicates(), on=["experiment", "seed"], how="inner")
        if not pc_sub.empty:
            complete = pc_sub.groupby(["experiment", "seed"])["class"].transform("nunique") == len(LABEL_ORDER)
            pc_sub = pc_sub[complete]

    expected = {(exp, int(seed)) for exp in sel_exps for seed in registry["models"][exp]["runs"]}
    for title, table in (("总体", selected), ("逐类", pc_sub)):
        present = set(zip(table["experiment"], table["seed"])) if not table.empty else set()
        missing = ", ".join(f"{exp}/seed {seed}" for exp, seed in sorted(expected - present))
        if missing:
            st.warning(f"{sel_split} / {sel_variant} 缺少完整{title}指标的运行有 {missing}。")

    agg_m = _aggregate_multiseed(m_sub, ["experiment", "variant", "group"], ["emr", "macro_f1"])
    agg_pc = (
        _aggregate_multiseed(pc_sub, ["experiment", "variant", "class"], ["precision", "recall", "f1"])
        if not pc_sub.empty
        else pd.DataFrame()
    )

    c_chart1, c_chart2 = st.columns(2)
    with c_chart1:
        st.plotly_chart(plot_order_emr(agg_m, decode_variant=sel_variant))
    with c_chart2:
        if not agg_pc.empty:
            st.plotly_chart(plot_per_class_f1(agg_pc, decode_variant=sel_variant))
        else:
            st.warning("逐类指标缺失或列不完整。请同步 per_class.csv 后刷新实验结果。")

    st.plotly_chart(plot_decode_comparison(agg_m, group_key="overall"))

    st.markdown(f"#### 分阶完全匹配率与样本数明细 (`{sel_split}` | `{sel_variant}`)")
    tbl_m = agg_m[agg_m["variant"] == sel_variant][
        ["experiment", "group", "n", "num_seeds", "emr_display", "macro_f1_display"]
    ].rename(
        columns={
            "experiment": "实验组",
            "group": "阶数分组",
            "n": "样本量(n)",
            "num_seeds": "种子数",
            "emr_display": "EMR",
            "macro_f1_display": "Macro-F1",
        }
    )
    st.dataframe(tbl_m, hide_index=True)

    st.markdown(f"#### 8类基础缺陷逐类指标（重点关注少数类 `NF` 与 `R`）")
    if not agg_pc.empty:
        tbl_pc = agg_pc[agg_pc["variant"] == sel_variant][
            ["experiment", "class", "support", "precision_display", "recall_display", "f1_display"]
        ].rename(
            columns={
                "experiment": "实验组",
                "class": "类别",
                "support": "正例数(Support)",
                "precision_display": "Precision",
                "recall_display": "Recall",
                "f1_display": "F1",
            }
        )
        st.dataframe(tbl_pc, hide_index=True)
    else:
        st.info("暂无可展示的逐类明细表（`per_class.csv` 未同步或筛选结果为空）。")

    # Representative failure case inspector
    st.markdown("#### 代表性失败案例复盘")
    exp_for_fail = st.selectbox("选择要检视失败样本的实验组", sorted(selected["experiment"].unique()))
    entry = registry["models"][exp_for_fail]
    demo_seed = str(entry.get("demo_seed", 42))
    rel_run = entry.get("runs", {}).get(demo_seed)
    if not rel_run or rel_run not in archive_index():
        st.info("缺少该运行的独立归档校验信息，暂不展示失败样本。")
        return
    try:
        corpus = try_load_corpus()
        if corpus is None:
            st.info("请同步数据集后查看失败案例。")
            return
        directory = resolve_data_path(Path("results") / rel_run)
        split_name = "standard" if exp_for_fail.startswith("A") else "comp_gen"
        ids = load_reviewed_split(split_name, corpus)[f"{sel_split}_ids"]
        _, truth, decoded = read_predictions(directory, rel_run, sel_split, corpus, ids)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.warning(f"{exp_for_fail} / seed {demo_seed} 预测文件或数据未通过核验，已跳过案例。{exc}")
        return
    mismatches = np.flatnonzero(np.any(truth != decoded[sel_variant], axis=1))[:12]
    if not len(mismatches):
        st.success("当前集合上无预测失配样本。")
        return
    cols = st.columns(4)
    for pos, row in enumerate(mismatches):
        sid = ids[row]
        actual = label_to_fine_class(truth[row])
        predicted = label_to_fine_class(decoded[sel_variant][row])
        title = f"{sid} | 真值 {actual} → 预测 {predicted}"
        with cols[pos % 4]:
            wafer = corpus.wafers[corpus.id_to_index[sid]]
            st.plotly_chart(make_wafer_figure(wafer, title=title, height=220))
