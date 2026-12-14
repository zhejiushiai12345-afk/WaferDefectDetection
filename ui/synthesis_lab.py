"""Page 2 — Denoised Union Synthesis Interactive Lab (Module B, SPEC v2.2 §7.3.2)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st

from src import LABEL_ORDER
from src.archive import verify_document
from src.augment import ALLOWED_SINGLE_SOURCES, make_paired_b2_b3
from src.dataset import label_to_fine_class
from src.paths import REPO_ROOT, resolve_data_path
from src.predict import predict
from ui.charts import make_wafer_figure
from ui.registry import (
    get_cached_model_bundle,
    get_current_registry,
    load_reviewed_split,
    resolve_registered_models,
    try_load_corpus,
)


def _load_pairs_manifest(mtime_ns: int, path_str: str) -> list[dict[str, Any]]:
    _ = mtime_ns
    p = Path(path_str)
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    verify_document("synthetic/pairs.jsonl", rows)
    return rows


def render_synthesis_lab_page() -> None:
    st.subheader("数据增强实验室（直接并集 B2 vs 8邻域去噪并集 B3）")
    st.caption(
        "说明：仅允许使用 `comp_gen.train` 单缺陷训练源图进行交互合成；输出标签为构造标签（非产线实测真值），"
        "本页合成图推理仅作算法机理演示，不写回冻结训练池，不计入测试泛化指标。"
    )

    corpus = try_load_corpus()
    cg_file = REPO_ROOT / "splits" / "comp_gen.json"
    if corpus is None or not cg_file.exists():
        st.warning("尚未检测到本地规范化数据集 `data/raw.npz` 或 `splits/comp_gen.json`。请先运行 `python -m src.dataset --download`。")
        return

    try:
        cg = load_reviewed_split("comp_gen", corpus)
    except (OSError, ValueError, KeyError) as exc:
        st.warning(f"训练划分无法核验，已停用合成。{exc}")
        return
    train_single_by_cls: dict[str, list[str]] = {c: [] for c in LABEL_ORDER}
    for sid in cg["train_ids"]:
        idx = corpus.id_to_index[sid]
        if int(corpus.orders[idx]) == 1:
            train_single_by_cls[corpus.fine_classes[idx]].append(sid)

    pairs_path = resolve_data_path("synthetic/pairs.jsonl")
    if not pairs_path.exists():
        pairs_path = REPO_ROOT / "synthetic" / "pairs.jsonl"
    try:
        manifest = _load_pairs_manifest(pairs_path.stat().st_mtime_ns if pairs_path.exists() else 0, str(pairs_path))
    except (OSError, ValueError, TypeError) as exc:
        st.warning(f"配对清单无法核验，已停用该清单的预设配对。{exc}")
        manifest = []
    if "syn_random_pick" in st.session_state and st.session_state["syn_random_pick"] not in manifest:
        del st.session_state["syn_random_pick"]

    # Build typical presets dynamically from manifest / training pool
    presets: dict[str, dict[str, Any]] = {}
    noisy_pairs = [r for r in manifest if r.get("deleted_pixels", 0) > 0 and not r.get("scratch_protected")]
    scratch_pairs = [r for r in manifest if r.get("scratch_protected") and r.get("deleted_pixels", 0) > 0]
    edge_pairs = [r for r in manifest if ("EL" in (r["class_a"], r["class_b"]) or "ER" in (r["class_a"], r["class_b"]))]
    zero_del_pairs = [r for r in manifest if r.get("deleted_pixels", 0) == 0]

    if noisy_pairs:
        r0 = noisy_pairs[0]
        presets[f"典型含噪去噪对 ({r0['fine_class']}, 删点={r0['deleted_pixels']})"] = r0
    if scratch_pairs:
        rs = scratch_pairs[0]
        presets[f"Scratch 形貌保护对 ({rs['fine_class']}, S跳过去噪)"] = rs
    if edge_pairs:
        re = edge_pairs[0]
        presets[f"边缘缺陷配对 ({re['fine_class']})"] = re
    if zero_del_pairs:
        rz = zero_del_pairs[0]
        presets[f"零删点干净源配对 ({rz['fine_class']})"] = rz
    if train_single_by_cls["C"] and train_single_by_cls["D"]:
        presets["非法互斥组合拦截演示 (C + D)"] = {
            "class_a": "C",
            "class_b": "D",
            "source_id_a": train_single_by_cls["C"][0],
            "source_id_b": train_single_by_cls["D"][0],
        }
    if train_single_by_cls["C"] and train_single_by_cls["NF"]:
        presets["非法 NF/R 参与混合拦截演示 (C + NF)"] = {
            "class_a": "C",
            "class_b": "NF",
            "source_id_a": train_single_by_cls["C"][0],
            "source_id_b": train_single_by_cls["NF"][0],
        }

    c_mode, c_rand = st.columns([3, 1])
    with c_mode:
        sel_mode = st.radio("配对选择方式", ["典型预置配对", "按缺陷类别筛选训练源"], horizontal=True)
    with c_rand:
        st.write("")
        if st.button("随机合法含噪配对"):
            pool = noisy_pairs if noisy_pairs else manifest
            if pool:
                picked = pool[int(np.random.randint(0, len(pool)))]
                st.session_state["syn_random_pick"] = picked
            else:
                st.warning("尚未生成 `synthetic/pairs.jsonl` 离线配对清单。")

    sid_a: str | None = None
    sid_b: str | None = None
    cls_a: str = "C"
    cls_b: str = "S"

    if "syn_random_pick" in st.session_state and sel_mode == "典型预置配对":
        rp = st.session_state["syn_random_pick"]
        st.info(f"当前展示随机抽取配对：`{rp.get('pair_id', '')}` ({rp['source_id_a']} + {rp['source_id_b']})")

    if sel_mode == "典型预置配对" and presets:
        p_keys = list(presets.keys())
        chosen_p = st.selectbox("选择预置演示配对", p_keys)
        if st.button("清除随机配对锁定") and "syn_random_pick" in st.session_state:
            del st.session_state["syn_random_pick"]
        item = st.session_state.get("syn_random_pick") or presets[chosen_p]
        cls_a, cls_b = item["class_a"], item["class_b"]
        sid_a, sid_b = item["source_id_a"], item["source_id_b"]
    else:
        col_a, col_b = st.columns(2)
        with col_a:
            cls_a = st.selectbox("源图 A 类别 (含非法类别供拦截验证)", list(LABEL_ORDER), index=0)
            opts_a = train_single_by_cls.get(cls_a, [])
            sid_a = st.selectbox("源图 A 训练样本 ID", opts_a[:100]) if opts_a else None
        with col_b:
            cls_b = st.selectbox("源图 B 类别", list(LABEL_ORDER), index=6)
            opts_b = train_single_by_cls.get(cls_b, [])
            sid_b = st.selectbox("源图 B 训练样本 ID", opts_b[:100]) if opts_b else None

    if not sid_a or not sid_b:
        st.warning("所选类别在 `comp_gen.train` 中无单缺陷样本。")
        return

    if sid_a not in train_single_by_cls.get(cls_a, []) or sid_b not in train_single_by_cls.get(cls_b, []):
        st.warning("配对中的来源与核验过的训练名单不符，已拒绝合成。")
        return
    ia = corpus.id_to_index[sid_a]
    ib = corpus.id_to_index[sid_b]
    wa, wb = corpus.wafers[ia], corpus.wafers[ib]
    ya, yb = corpus.y[ia], corpus.y[ib]

    try:
        out_b2, out_b3, y_mix, meta = make_paired_b2_b3(
            wa, wb, ya, yb, cls_a, cls_b, allow_iou_fallback=True, max_area=1
        )
    except ValueError as exc:
        st.error(f"配对被合成契约合法拦截：{exc}")
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(make_wafer_figure(wa, f"源图 A: {sid_a} ({cls_a})"))
        with c2:
            st.plotly_chart(make_wafer_figure(wb, f"源图 B: {sid_b} ({cls_b})"))
        return

    diff_mask = (out_b2 == 2) & (out_b3 == 1)
    g1, g2, g3, g4 = st.columns(4)
    with g1:
        st.plotly_chart(
            make_wafer_figure(wa, f"源图 A: {sid_a} ({cls_a}, 失效={meta['source_a_fails_raw']})"),
        )
    with g2:
        st.plotly_chart(
            make_wafer_figure(wb, f"源图 B: {sid_b} ({cls_b}, 失效={meta['source_b_fails_raw']})"),
        )
    with g3:
        st.plotly_chart(
            make_wafer_figure(out_b2, f"B2 直接并集 (失效={meta['b2_fails']})"),
        )
    with g4:
        st.plotly_chart(
            make_wafer_figure(
                out_b3,
                f"B3 去噪并集 (失效={meta['b3_fails']}, 亮黄删点={meta['deleted_pixels']})",
                highlight_mask=diff_mask,
            ),
        )

    st.caption(
        "图例：深灰=背景(0) ｜ 蓝色=合格晶粒(1) ｜ 红色=失效晶粒(2) ｜ "
        "**亮黄色(#FFC107)=B2失效而B3滤除恢复为合格的孤立噪点（仅显示层叠层，底层仍为离散 0/1/2）**"
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("构造标签 (非实测真值)", label_to_fine_class(y_mix))
    m2.metric("有效掩膜 IoU / 模式", f"{meta['mask_iou']:.4f} ({meta['match_mode']})")
    m3.metric("去噪滤除孤立点数", f"{meta['deleted_pixels']} px")
    m4.metric("Scratch 形貌保护", "已启用（跳过 S 源去噪）" if meta["scratch_protected"] else "未触发（常规8邻域去噪）")

    # Download .npy & on-page B1/B3 inference
    dl_col1, dl_col2, inf_col = st.columns([1, 1, 2])
    buf_b2, buf_b3 = io.BytesIO(), io.BytesIO()
    np.save(buf_b2, out_b2, allow_pickle=False)
    np.save(buf_b3, out_b3, allow_pickle=False)
    with dl_col1:
        st.download_button(
            "下载 B2 直接并集 (.npy)",
            data=buf_b2.getvalue(),
            file_name=f"B2_{sid_a}_{sid_b}.npy",
            mime="application/octet-stream",
        )
    with dl_col2:
        st.download_button(
            "下载 B3 去噪并集 (.npy)",
            data=buf_b3.getvalue(),
            file_name=f"B3_{sid_a}_{sid_b}.npy",
            mime="application/octet-stream",
        )

    registry = get_current_registry()
    avail = resolve_registered_models(registry)
    b_models = [m for m in ("B1", "B3") if m in avail]
    with inf_col:
        if not b_models:
            st.info("B1 / B3 正式模型权重尚未登记在 `frozen_registry.json` 中；登记后可在本页直接运行同图推理。")
        elif st.button("对当前 B3 合成图运行 B1 / B3 对比推理"):
            for mid in b_models:
                try:
                    bundle = get_cached_model_bundle(str(avail[mid]["checkpoint"]), avail[mid]["mtime_ns"])
                    r = predict(out_b3, bundle, decode_mode="val_threshold+constraint")
                except (OSError, ValueError, RuntimeError) as exc:
                    st.warning(f"模型 {mid} 无法加载或推理，已跳过。{exc}")
                    continue
                st.write(
                    f"- **`{mid}`** 预测组合: `{r['fine_class']}` ｜ 8维Sigmoid得分: "
                    + ", ".join(f"{LABEL_ORDER[i]}:{r['scores'][i]:.2f}" for i in range(8))
                )
