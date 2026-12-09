"""Page 1 — Intelligent Defect Diagnosis & Multi-Model Comparison (Module C, SPEC v2.2 §7.3.1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from src import LABEL_ORDER, NUM_CLASSES
from src.dataset import hash_wafer, label_to_fine_class
from src.evaluate import DECODE_MODES
from src.explain import gradcam
from src.paths import REPO_ROOT
from src.predict import load_uploaded_npy, predict
from ui.charts import make_gradcam_figure, make_wafer_figure
from ui.registry import (
    get_cached_model_bundle,
    get_current_registry,
    is_test_demo_unlocked,
    load_defect_knowledge,
    load_demo_cases,
    resolve_registered_models,
    try_load_corpus,
)


def _get_split_test_ids() -> set[str]:
    cg_path = REPO_ROOT / "splits" / "comp_gen.json"
    std_path = REPO_ROOT / "splits" / "standard.json"
    for p in (cg_path, std_path):
        if p.exists():
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
                return set(doc.get("test_ids", []))
            except Exception:
                continue
    return set()


def _get_unseen_high_order_test_ids() -> set[str]:
    cg_path = REPO_ROOT / "splits" / "comp_gen.json"
    if not cg_path.exists():
        return set()
    try:
        doc = json.loads(cg_path.read_text(encoding="utf-8"))
        return set(doc.get("test_subsets", {}).get("order_3_4", []))
    except Exception:
        return set()


def _fallback_val_cases(corpus: Any = None) -> list[dict[str, Any]]:
    """Build safe development-stage sample selector strictly from validation IDs (never touches test)."""
    if corpus is None:
        corpus = try_load_corpus()
    if corpus is None:
        return []
    cg_path = REPO_ROOT / "splits" / "comp_gen.json"
    std_path = REPO_ROOT / "splits" / "standard.json"
    split_path = cg_path if cg_path.exists() else std_path
    if not split_path.exists():
        return []

    doc = json.loads(split_path.read_text(encoding="utf-8"))
    val_ids = doc.get("val_ids", [])
    test_id_set = set(doc.get("test_ids", [])) | _get_split_test_ids()
    seen_orders: dict[int, int] = {}
    cases: list[dict[str, Any]] = []
    for sid in val_ids:
        if sid in test_id_set or sid not in corpus.id_to_index:
            continue
        idx = corpus.id_to_index[sid]
        order = int(corpus.orders[idx])
        fc = corpus.fine_classes[idx]
        if seen_orders.get(order, 0) < 2 or fc in ("S", "NF"):
            if len(cases) >= 8 and fc not in ("S", "NF"):
                continue
            seen_orders[order] = seen_orders.get(order, 0) + 1
            cases.append(
                {
                    "case_id": sid,
                    "sample_id": sid,
                    "split": "val",
                    "title": f"[验证集] {sid} | {fc} ({order}阶)",
                }
            )
        if len(cases) >= 10:
            break
    return cases


def _fallback_test_cases(corpus: Any = None) -> list[dict[str, Any]]:
    """Build verified test sample selector from splits/comp_gen.json after D6 unified test evaluation."""
    if corpus is None:
        corpus = try_load_corpus()
    cg_path = REPO_ROOT / "splits" / "comp_gen.json"
    if corpus is None or not cg_path.exists():
        return []
    cg = json.loads(cg_path.read_text(encoding="utf-8"))
    test_ids = cg.get("test_ids", [])
    seen_orders: dict[int, int] = {}
    cases: list[dict[str, Any]] = []
    for sid in test_ids:
        if sid not in corpus.id_to_index:
            continue
        idx = corpus.id_to_index[sid]
        order = int(corpus.orders[idx])
        fc = corpus.fine_classes[idx]
        if seen_orders.get(order, 0) < 2 or fc in ("S", "NF"):
            if len(cases) >= 8 and fc not in ("S", "NF"):
                continue
            seen_orders[order] = seen_orders.get(order, 0) + 1
            cases.append(
                {
                    "case_id": sid,
                    "sample_id": sid,
                    "split": "test",
                    "title": f"{sid} | {fc} ({order}阶)",
                }
            )
        if len(cases) >= 10:
            break
    return cases


def select_diagnosis_cases(
    registry: dict[str, Any],
    available_models: dict[str, dict[str, Any]],
    corpus: Any = None,
    demo_file: Path | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Return `(case_split, cases)` enforcing test-set sealing before D6 freeze.

    - Before D6 unified test evaluation is completed and published (`status == 'frozen'`):
      returns `('val', _fallback_val_cases)` strictly from `val_ids` (zero test exposure).
    - After D6 freeze:
      loads curated `assets/demo_cases.json` (verified against `test_ids`) or `_fallback_test_cases`.
    """
    if not is_test_demo_unlocked(registry, available_models):
        return "val", _fallback_val_cases(corpus=corpus)

    test_id_set = _get_split_test_ids()
    dfile = demo_file if demo_file is not None else (REPO_ROOT / "assets" / "demo_cases.json")
    raw_cases: list[dict[str, Any]] = []
    if dfile.exists():
        if demo_file is None:
            raw_cases = load_demo_cases(dfile.stat().st_mtime)
        else:
            raw_cases = json.loads(dfile.read_text(encoding="utf-8")).get("cases", [])

    verified_cases = [
        c for c in raw_cases if c.get("sample_id") in test_id_set
    ]
    if not verified_cases:
        verified_cases = _fallback_test_cases(corpus=corpus)
    return "test", verified_cases


def render_diagnosis_page() -> None:
    st.subheader("智能缺陷诊断（多模型同屏比较 & 多标签 Grad-CAM）")
    st.caption(
        "说明：输出得分为未校准 Sigmoid 响应；全零预测仅表示未检出已知 8 类模式，不等同于产线放行合格。"
    )

    registry = get_current_registry()
    available_models = resolve_registered_models(registry)
    knowledge = load_defect_knowledge()
    corpus = try_load_corpus()
    case_split, builtin_cases = select_diagnosis_cases(registry, available_models, corpus=corpus)
    unseen_b_ids = _get_unseen_high_order_test_ids() if case_split == "test" else set()

    if case_split != "test":
        st.info(
            "测试集当前处于 D6 开封前封存状态：开发期默认仅展示验证集案例（严禁提前展示测试样本与真值）；"
            "待正式运行清单锁定并完成统一测试评估、发布 `status=frozen` 注册表后自动开放测试案例。"
        )

    col_src, col_cfg = st.columns([3, 2])
    wafer: np.ndarray | None = None
    y_true: np.ndarray | None = None
    sample_label = ""
    is_unseen_high_order = False

    builtin_mode_label = "预置数据集测试案例" if case_split == "test" else "预置验证集案例（开发期）"

    with col_src:
        input_mode = st.radio("样本输入来源", [builtin_mode_label, "上传单张 .npy 晶圆矩阵"], horizontal=True)
        if input_mode == builtin_mode_label:
            if not builtin_cases or corpus is None:
                st.warning("尚未检测到本地数据集或预置案例。请先运行 `python -m src.dataset --download` 或切换至 `.npy` 上传。")
            else:
                options = {c.get("title", c["sample_id"]): c for c in builtin_cases}
                select_prompt = "选择测试案例" if case_split == "test" else "选择验证集案例"
                chosen_title = st.selectbox(select_prompt, list(options.keys()))
                chosen = options[chosen_title]
                sid = chosen["sample_id"]
                if sid in corpus.id_to_index:
                    idx = corpus.id_to_index[sid]
                    wafer = corpus.wafers[idx]
                    y_true = corpus.y[idx]
                    prefix = "" if case_split == "test" else "[验证集] "
                    sample_label = f"{prefix}{sid}（真值: {corpus.fine_classes[idx]}，{int(corpus.orders[idx])}阶）"
                    is_unseen_high_order = (case_split == "test") and (sid in unseen_b_ids)
        else:
            up = st.file_uploader("上传 52×52 离散晶圆文件 (.npy, ≤1MB, 仅含 0/1/2)", type=["npy"])
            if up is not None:
                try:
                    wafer = load_uploaded_npy(up)
                    sample_label = f"外部上传: {up.name}（无真值标签）"
                except Exception as exc:
                    st.error(f"非法晶圆文件被拒绝：{exc}")

    with col_cfg:
        decode_mode = st.selectbox(
            "解码协议（切换不改变原始 Sigmoid 得分）",
            list(DECODE_MODES),
            format_func=lambda m: {
                "raw": "raw@0.5（固定 0.5 阈值）",
                "val_threshold": "val_threshold（验证集逐类最优 F1 阈值）",
                "val_threshold+constraint": "val_threshold+constraint（阈值 + 数据集余量互斥约束）",
            }[m],
        )
        preferred_order = ["B3", "B2", "B1", "A2", "A1", "A4", "A3"]
        ordered_avail = [m for m in preferred_order if m in available_models] + [
            m for m in available_models if m not in preferred_order
        ]
        primary_model_id = (
            st.selectbox("主演示模型（详细得分与 Grad-CAM）", ordered_avail, index=0)
            if ordered_avail
            else None
        )

    if wafer is None:
        return

    c_img, c_meta = st.columns([1, 2])
    with c_img:
        st.plotly_chart(make_wafer_figure(wafer, title=sample_label or "输入晶圆图"), use_container_width=True)
        st.caption("图例：深灰=背景(0) ｜ 蓝色=合格晶粒(1) ｜ 红色=失效晶粒(2)")
    with c_meta:
        valid_cnt = int((wafer != 0).sum())
        fail_cnt = int((wafer == 2).sum())
        st.markdown(f"- **晶圆指纹**: `{hash_wafer(wafer)[:12]}` ｜ **有效晶粒**: `{valid_cnt}` ｜ **失效晶粒**: `{fail_cnt}` ({fail_cnt/max(valid_cnt,1):.1%})")
        if is_unseen_high_order:
            st.info("该样本属于经划分索引核验的三/四阶测试样本：**B 组（B1/B2/B3）训练与验证阶段均未见过该高阶标签组合**。")
        if y_true is not None:
            true_active = [LABEL_ORDER[i] for i in range(NUM_CLASSES) if y_true[i] >= 0.5]
            st.markdown(f"- **数据集原始标签**: `{label_to_fine_class(y_true)}` ({len(true_active)}阶)")
        else:
            st.markdown("- **真值状态**: 外部上传样本无测量真值，不展示准确率/漏报/误报。")

    if not available_models:
        st.warning(
            "当前 `results/frozen_registry.json` 中尚未登记正式模型权重（严禁展示模拟/伪造推理结果）。"
            "在 Colab 完成训练并同步权重至 Google Drive 后，此处将自动激活 A2/B1/B2/B3 真实同屏推理。"
        )
        return

    run_btn = st.button("运行多模型同屏诊断与 Grad-CAM", type="primary")
    state_key = f"diag_{hash_wafer(wafer)}_{ registry.get('version','') }"
    if run_btn or st.session_state.get("last_diag_key") == state_key:
        st.session_state["last_diag_key"] = state_key
    else:
        return

    # 1. Side-by-side comparison across default models A2, B1, B2, B3 (+ any selected optional model)
    compare_ids = [m for m in ["A2", "B1", "B2", "B3"] if m in available_models]
    if primary_model_id and primary_model_id not in compare_ids:
        compare_ids.append(primary_model_id)

    preds_by_model: dict[str, dict[str, Any]] = {}
    comp_rows: list[dict[str, Any]] = []
    for mid in compare_ids:
        info = available_models[mid]
        try:
            bundle = get_cached_model_bundle(str(info["checkpoint"]), info["mtime"])
            res = predict(wafer, bundle, decode_mode=decode_mode)
            preds_by_model[mid] = res
            row: dict[str, Any] = {
                "模型": mid,
                "架构": res["arch"],
                "预测组合": res["fine_class"],
                "预测阶数": res["order"],
            }
            if y_true is not None:
                yt_b = (y_true >= 0.5).astype(int)
                yp_b = res["labels"].astype(int)
                tp = [LABEL_ORDER[i] for i in range(NUM_CLASSES) if yt_b[i] == 1 and yp_b[i] == 1]
                fn = [LABEL_ORDER[i] for i in range(NUM_CLASSES) if yt_b[i] == 1 and yp_b[i] == 0]
                fp = [LABEL_ORDER[i] for i in range(NUM_CLASSES) if yt_b[i] == 0 and yp_b[i] == 1]
                row["完全匹配(EMR)"] = "是" if np.array_equal(yt_b, yp_b) else "否"
                row["正确检出(TP)"] = ",".join(tp) or "—"
                row["漏检(FN)"] = ",".join(fn) or "—"
                row["误报(FP)"] = ",".join(fp) or "—"
            comp_rows.append(row)
        except Exception as exc:
            st.error(f"模型 {mid} 加载或推理失败：{exc}")

    st.markdown("#### 多模型同屏对比")
    if comp_rows:
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    # 2. Detailed 8-dim score breakdown & Grad-CAM for primary model
    if primary_model_id and primary_model_id in preds_by_model:
        p_res = preds_by_model[primary_model_id]
        st.markdown(f"#### 主演示模型 `{primary_model_id}` 8维得分明细")
        score_rows = []
        for i, cls_code in enumerate(LABEL_ORDER):
            meta_lbl = knowledge.get("labels", {}).get(cls_code, {})
            r_item: dict[str, Any] = {
                "标签": cls_code,
                "缺陷名称": meta_lbl.get("name", cls_code),
                "原始Sigmoid得分": round(float(p_res["scores"][i]), 4),
                "验证集阈值": round(float(p_res["thresholds"][i]), 4),
                "raw@0.5": int(p_res["raw_labels"][i]),
                f"当前解码({decode_mode})": int(p_res["labels"][i]),
            }
            if y_true is not None:
                r_item["真值"] = int(y_true[i] >= 0.5)
            score_rows.append(r_item)
        st.dataframe(pd.DataFrame(score_rows), use_container_width=True, hide_index=True)

        # Process troubleshooting hints
        st.markdown("#### 潜在工艺排查方向（静态知识库）")
        if p_res["active_classes"]:
            for cls_code in p_res["active_classes"]:
                info_k = knowledge.get("labels", {}).get(cls_code, {})
                st.markdown(f"- **`{cls_code}` {info_k.get('name', '')}**：{info_k.get('direction', '')}")
        else:
            st.markdown("- **未检出已知缺陷标签**（全零预测）。")
        st.caption(f"免责声明：{knowledge.get('disclaimer', '')}")

        # Tiled Multi-Label Grad-CAM
        st.markdown(f"#### `{primary_model_id}` 多标签 Grad-CAM 关注区域")
        st.caption("注：Grad-CAM 仅反映模型对应类别 Logit 的空间梯度关注区域，不代表逐晶粒定位真值或物理因果证明。")
        p_info = available_models[primary_model_id]
        p_bundle = get_cached_model_bundle(str(p_info["checkpoint"]), p_info["mtime"])

        cam_targets = list(p_res["active_classes"])
        manual_cls = st.selectbox(
            "可选：手动查看指定候选标签热力图（含非阳性预测）",
            ["（仅显示当前阳性预测标签）"] + list(LABEL_ORDER),
        )
        if manual_cls != "（仅显示当前阳性预测标签）" and manual_cls not in cam_targets:
            cam_targets.append(manual_cls)

        if not cam_targets:
            st.info("当前预测为全零（正常/未检出），默认不展示缺陷热力图；可在上方下拉框手动选择候选类别探查。")
        else:
            cols = st.columns(min(len(cam_targets), 4))
            for idx_c, cls_code in enumerate(cam_targets):
                is_pos = cls_code in p_res["active_classes"]
                cam_out = gradcam(wafer, p_bundle, cls_code)
                with cols[idx_c % len(cols)]:
                    tag = "阳性预测" if is_pos else "非阳性手动探查"
                    if not cam_out["supported"]:
                        st.warning(f"`{cls_code}`：该模型暂未适配热力图（不冒用其他模型热图）。")
                    elif cam_out["is_zero"]:
                        st.info(f"`{cls_code}` ({tag})：有效区域梯度/激活为零，无显著热点。")
                    else:
                        title = f"{primary_model_id} | {cls_code} ({tag})"
                        st.plotly_chart(
                            make_gradcam_figure(wafer, cam_out["heatmap"], title=title),
                            use_container_width=True,
                        )
