"""Page 3 — Frozen Experiment Evaluation Center (Module C, SPEC v2.2 §7.3.3)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.evaluate import DECODE_MODES
from src.paths import resolve_data_path
from ui.charts import make_wafer_figure, plot_decode_comparison, plot_order_emr, plot_per_class_f1
from ui.registry import get_current_registry, load_registered_tables, try_load_corpus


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
    st.subheader("实验评估中心（冻结指标看板、解码对比与失败案例）")
    registry = get_current_registry()

    if not registry.get("models"):
        st.info(
            "当前 `results/frozen_registry.json` 状态为 `"
            + str(registry.get("status", "unfrozen"))
            + "`，尚无已冻结实验结果（严禁扫描目录猜测运行版本或填充模拟数字）。\n\n"
            "在 Colab 完成训练并于统一评估后写入 `results/frozen_registry.json`，本页将自动呈现全部正式表格、分阶柱状图与失败案例。"
        )
        return

    metrics_df, per_class_df = load_registered_tables(json.dumps(registry, sort_keys=True))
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
        sel_variant = st.selectbox("主展示解码模式", list(DECODE_MODES), index=0)
    with f3:
        all_exps = sorted(metrics_df["experiment"].unique().tolist())
        sel_exps = st.multiselect("筛选实验组", all_exps, default=all_exps)

    m_sub = metrics_df[(metrics_df["split"] == sel_split) & (metrics_df["experiment"].isin(sel_exps))].copy()
    pc_sub = per_class_df[(per_class_df["split"] == sel_split) & (per_class_df["experiment"].isin(sel_exps))].copy()

    if m_sub.empty:
        st.warning("当前筛选条件下无评估记录。")
        return

    agg_m = _aggregate_multiseed(m_sub, ["experiment", "variant", "group"], ["emr", "macro_f1"])
    agg_pc = _aggregate_multiseed(pc_sub, ["experiment", "variant", "class"], ["precision", "recall", "f1"])

    c_chart1, c_chart2 = st.columns(2)
    with c_chart1:
        st.plotly_chart(plot_order_emr(agg_m, decode_variant=sel_variant), use_container_width=True)
    with c_chart2:
        st.plotly_chart(plot_per_class_f1(agg_pc, decode_variant=sel_variant), use_container_width=True)

    st.plotly_chart(plot_decode_comparison(agg_m, group_key="overall"), use_container_width=True)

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
    st.dataframe(tbl_m, use_container_width=True, hide_index=True)

    st.markdown(f"#### 8类基础缺陷逐类指标（重点关注少数类 `NF` 与 `R`）")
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
    st.dataframe(tbl_pc, use_container_width=True, hide_index=True)

    # Representative failure case inspector
    st.markdown("#### 代表性失败案例复盘")
    corpus = try_load_corpus()
    exp_for_fail = st.selectbox("选择要检视失败样本的实验组", sel_exps)
    if exp_for_fail and corpus is not None:
        entry = registry["models"].get(exp_for_fail, {})
        demo_seed = str(entry.get("demo_seed", 42))
        rel_run = entry.get("runs", {}).get(demo_seed)
        if rel_run:
            suffix = "" if sel_split == "test" else f"_{sel_split}"
            pred_csv = resolve_data_path(Path("results") / rel_run / f"predictions{suffix}.csv")
            if pred_csv.exists():
                df_pred = pd.read_csv(pred_csv)
                pred_col = f"pred_{sel_variant}"
                if pred_col in df_pred.columns:
                    mismatches = df_pred[df_pred["y_true"] != df_pred[pred_col]].head(12)
                    if mismatches.empty:
                        st.success("当前集合上无预测失配样本。")
                    else:
                        cols = st.columns(4)
                        for i_r, (_, row) in enumerate(mismatches.iterrows()):
                            sid = row["sample_id"]
                            if sid in corpus.id_to_index:
                                idx = corpus.id_to_index[sid]
                                yt_v = np.array(json.loads(row["y_true"]))
                                yp_v = np.array(json.loads(row[pred_col]))
                                from src.dataset import label_to_fine_class

                                title = f"{sid} | 真:{label_to_fine_class(yt_v)} → 预:{label_to_fine_class(yp_v)}"
                                with cols[i_r % 4]:
                                    st.plotly_chart(
                                        make_wafer_figure(corpus.wafers[idx], title=title, height=220),
                                        use_container_width=True,
                                    )
