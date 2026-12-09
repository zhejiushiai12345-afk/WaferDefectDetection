"""Shared wafer visualization and Plotly statistical charts (SPEC v2.2 §5.2, §7.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Industrial dark palette: 0=slate background, 1=blue normal die, 2=red failed die, 3=yellow deleted highlight
COLOR_BG = np.array([30, 41, 59], dtype=np.uint8)       # #1E293B
COLOR_PASS = np.array([59, 130, 246], dtype=np.uint8)   # #3B82F6
COLOR_FAIL = np.array([239, 68, 68], dtype=np.uint8)    # #EF4444
COLOR_DIFF = np.array([255, 193, 7], dtype=np.uint8)    # #FFC107


def wafer_to_rgb(wafer: np.ndarray, highlight_mask: np.ndarray | None = None) -> np.ndarray:
    """Render discrete 0/1/2 wafer matrix to uint8(52,52,3) RGB without mutating input."""
    rgb = np.empty((wafer.shape[0], wafer.shape[1], 3), dtype=np.uint8)
    rgb[:] = COLOR_BG
    rgb[wafer == 1] = COLOR_PASS
    rgb[wafer == 2] = COLOR_FAIL
    if highlight_mask is not None:
        rgb[np.asarray(highlight_mask, dtype=bool)] = COLOR_DIFF
    return rgb


def make_wafer_figure(
    wafer: np.ndarray,
    title: str = "",
    highlight_mask: np.ndarray | None = None,
    height: int = 280,
) -> go.Figure:
    rgb = wafer_to_rgb(wafer, highlight_mask=highlight_mask)
    fig = px.imshow(rgb)
    fig.update_layout(
        title=dict(text=title, font=dict(size=13)),
        margin=dict(l=6, r=6, t=32, b=6),
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return fig


def make_gradcam_figure(wafer: np.ndarray, heatmap: np.ndarray, title: str = "", height: int = 260) -> go.Figure:
    """Overlay valid-region Grad-CAM heatmap onto dimmed wafer silhouette."""
    base = wafer_to_rgb(wafer).astype(np.float32) * 0.35
    valid = wafer != 0
    hm = np.clip(heatmap, 0.0, 1.0)
    # Warm jet-like blend for heatmap intensity inside valid region
    r = np.clip(255.0 * np.minimum(1.0, 1.5 * hm), 0, 255)
    g = np.clip(255.0 * np.sin(np.pi * hm), 0, 255)
    b = np.clip(255.0 * (1.0 - hm) * 0.5, 0, 255)
    heat_rgb = np.stack([r, g, b], axis=-1)

    blended = base.copy()
    alpha = (hm[..., None] * 0.78)
    blended[valid] = (1.0 - alpha[valid]) * base[valid] + alpha[valid] * heat_rgb[valid]
    blended[~valid] = COLOR_BG

    fig = px.imshow(blended.astype(np.uint8))
    fig.update_layout(
        title=dict(text=title, font=dict(size=13)),
        margin=dict(l=6, r=6, t=32, b=6),
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return fig


def plot_order_emr(df_metrics: pd.DataFrame, decode_variant: str = "raw") -> go.Figure:
    """Shared grouped bar chart of EMR across defect orders (0..4 and 3+4)."""
    sub = df_metrics[df_metrics["variant"] == decode_variant].copy()
    order_labels = {
        "overall": "总体",
        "order_0": "0阶(正常)",
        "order_1": "1阶(单缺陷)",
        "order_2": "2阶(二混合)",
        "order_3": "3阶(未见三混)",
        "order_4": "4阶(未见四混)",
        "order_3_4": "3+4阶合并",
    }
    sub["group_label"] = sub["group"].map(order_labels).fillna(sub["group"])
    sub = sub.dropna(subset=["emr"])

    error_y = "emr_std" if "emr_std" in sub.columns else None
    fig = px.bar(
        sub,
        x="group_label",
        y="emr",
        color="experiment",
        barmode="group",
        error_y=error_y,
        text_auto=".3f",
        labels={"group_label": "缺陷阶数分组", "emr": "Exact Match Ratio (EMR)", "experiment": "实验组"},
        title=f"分阶完全匹配率对比 (解码模式: {decode_variant})",
    )
    fig.update_layout(yaxis=dict(range=[0, 1.05]), height=400, paper_bgcolor="rgba(0,0,0,0)")
    return fig


def plot_per_class_f1(df_per_class: pd.DataFrame, decode_variant: str = "raw") -> go.Figure:
    """Shared grouped bar chart of per-class F1 across the 8 basic defect labels."""
    sub = df_per_class[df_per_class["variant"] == decode_variant].copy()
    error_y = "f1_std" if "f1_std" in sub.columns else None
    fig = px.bar(
        sub,
        x="class",
        y="f1",
        color="experiment",
        barmode="group",
        error_y=error_y,
        text_auto=".3f",
        labels={"class": "基础缺陷类别", "f1": "F1 Score", "experiment": "实验组"},
        title=f"8类基础缺陷逐类 F1 对比 (解码模式: {decode_variant})",
    )
    fig.update_layout(yaxis=dict(range=[0, 1.05]), height=400, paper_bgcolor="rgba(0,0,0,0)")
    return fig


def plot_decode_comparison(df_metrics: pd.DataFrame, group_key: str = "overall") -> go.Figure:
    """Compare raw@0.5 vs val_threshold vs val_threshold+constraint EMR across experiments."""
    sub = df_metrics[df_metrics["group"] == group_key].dropna(subset=["emr"]).copy()
    fig = px.bar(
        sub,
        x="experiment",
        y="emr",
        color="variant",
        barmode="group",
        text_auto=".3f",
        labels={"experiment": "实验组", "emr": "EMR", "variant": "解码协议"},
        title=f"三种解码协议 EMR 对比 ({group_key})",
    )
    fig.update_layout(yaxis=dict(range=[0, 1.05]), height=380, paper_bgcolor="rgba(0,0,0,0)")
    return fig
