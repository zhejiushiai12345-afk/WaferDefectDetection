"""WaferScope — Streamlit Research & Analysis Platform entry point (SPEC v2.2 §7.3)."""

from __future__ import annotations

import streamlit as st

from src import LABEL_ORDER
from src.paths import REPO_ROOT, get_drive_root
from ui.analytics import render_analytics_page
from ui.diagnosis import render_diagnosis_page
from ui.registry import get_current_registry, load_reviewed_split, resolve_registered_models, try_load_corpus
from ui.synthesis_lab import render_synthesis_lab_page

st.set_page_config(
    page_title="WaferScope | 混合型晶圆缺陷识别研究平台",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _render_sidebar_overview() -> str:
    with st.sidebar:
        st.markdown("## WaferScope v2.2")
        st.caption("混合型晶圆图多标签缺陷识别与低阶合成泛化研究系统")

        page = st.radio(
            "功能模块导航",
            ["智能缺陷诊断", "数据增强实验室", "实验评估中心"],
            index=0,
        )

        st.divider()
        st.markdown("##### 数据与实验状态")
        corpus = try_load_corpus()
        if corpus is not None:
            st.markdown(f"- **数据集规模**: `{len(corpus.sample_ids):,}` 张 (52×52)")
            st.markdown(f"- **数据指纹**: `{corpus.dataset_fingerprint}`")
        else:
            st.markdown("- **数据集规模**: 未加载 (`data/raw.npz`)")

        std_path = REPO_ROOT / "splits" / "standard.json"
        cg_path = REPO_ROOT / "splits" / "comp_gen.json"
        if std_path.exists() and cg_path.exists():
            try:
                std_doc = load_reviewed_split("standard", corpus)
                cg_doc = load_reviewed_split("comp_gen", corpus)
            except (OSError, ValueError, KeyError) as exc:
                st.warning(f"划分尚未通过核验，暂不显示样本统计。{exc}")
                std_doc = cg_doc = None
        else:
            std_doc = cg_doc = None
        if std_doc and cg_doc:
            st.markdown(
                f"- **Standard 划分**: `{len(std_doc['train_ids'])} / {len(std_doc['val_ids'])} / {len(std_doc['test_ids'])}`"
            )
            st.markdown(
                f"- **Comp_gen 划分**: `{len(cg_doc['train_ids'])} / {len(cg_doc['val_ids'])} / {len(cg_doc['test_ids'])}`"
            )

        st.markdown(f"- **基础缺陷维度**: `8维` ({', '.join(LABEL_ORDER)})")

        reg = get_current_registry()
        avail = resolve_registered_models(reg)
        if avail:
            st.markdown(f"- **已冻结模型**: `{', '.join(sorted(avail.keys()))}`")
        else:
            st.markdown(f"- **注册表状态**: `{reg.get('status', 'unfrozen')}` (0 个已冻结权重)")

        st.caption(f"存储根路径: `{get_drive_root(create=False)}`")
    return page


def main() -> None:
    page = _render_sidebar_overview()
    if page == "智能缺陷诊断":
        render_diagnosis_page()
    elif page == "数据增强实验室":
        render_synthesis_lab_page()
    elif page == "实验评估中心":
        render_analytics_page()


if __name__ == "__main__":
    main()
