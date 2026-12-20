# -*- coding: utf-8 -*-
"""
Dashboard Tương tác 3 Cấp độ & Trợ lý Ảo CX - Highlands Coffee (BG6 & BG7)
Hồ sơ: HLC-CX-DA-01 | Đơn vị thực hiện: Nhóm 5 - Lớp QTKD 2 | GVHD: Cô Nguyễn Ngọc Vân Khanh
Phụ trách chính: Vũ Anh Thư & Nguyễn Thu Hương

Phong cách giao diện: Apple iOS 3D Liquid Glass & Tactile Elevation (100% tiếng Việt)
- Trang 1: Chiến lược (Ban Giám đốc / CEO)
- Trang 2: Chiến thuật (Quản lý Vùng / TP Vận hành & Marketing)
- Trang 3: Vận hành (Trực chiến hằng tuần & Khoan sâu 160 cửa hàng)
- Trang 4: Trợ lý Ảo AI Agent CX (Kiến trúc 3 lớp chống sai lệch số liệu)
"""

from __future__ import annotations

import pathlib
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components

# Đảm bảo import được gói app khi chạy qua `streamlit run app/dashboard_app.py`
ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.cx_agent import (
    HighlandsCXAgent,
    MODEL_ID as AGENT_MODEL_ID,
    SAMPLE_DEMO_QUESTIONS,
)
from app.data_loader import (
    ASPECTS,
    ASPECT_LABELS_VI,
    ASPECT_SHORT_VI,
    BRAND_COLORS,
    HYPOTHESES_SUMMARY_TABLE,
    TIME_PERIOD_OPTIONS,
    apply_filters,
    compute_aspect_pareto,
    compute_city_brand_comparison,
    compute_dynamic_bayesian,
    compute_monthly_rm07_series,
    compute_region_manager_summary,
    compute_storetype_aspect_heatmap,
    compute_strategic_kpis,
    get_filter_defaults,
    get_store_drilldown,
    is_full_default_scope,
    load_all_data,
)

# =============================================================================
# CẤU HÌNH TRANG & HÀM ĐỊNH DẠNG TIẾNG VIỆT
# =============================================================================
st.set_page_config(
    page_title="Highlands Coffee CX - Bảng điều khiển 3 Cấp độ (Nhóm 5)",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Bảng màu đồng bộ ấm thương hiệu Highlands Coffee cho biểu đồ
WARM_PALETTE = {
    "red": "#B22830",
    "red_deep": "#8E1D24",
    "coral": "#D14949",
    "gold": "#C9A25B",
    "brown": "#53382C",
    "taupe": "#8C7A70",
    "sand": "#CFC6BE",
    "green": "#1B7F4E",
}

# Tùy chọn mặc định 1 dòng cho 4 bộ lọc Selectbox ở Sidebar
CITY_ALL_OPT = "Tất cả (5 Thành phố · 160 quán)"
TYPE_ALL_OPT = "Tất cả (5 Loại hình)"
RM_ALL_OPT = "Tất cả (RM01 - RM10)"
SRC_ALL_OPT = "Tất cả (4 kênh)"


def fmt_int(val: Any) -> str:
    """Định dạng số nguyên dùng dấu chấm phân tách hàng nghìn kiểu Việt Nam (VD: 26.229)."""
    try:
        return f"{int(round(float(val))):,}".replace(",", ".")
    except Exception:
        return str(val)


def fmt_num(val: Any, decimals: int = 2, signed: bool = False) -> str:
    """Định dạng số thập phân dùng dấu phẩy chuẩn tiếng Việt (VD: 4,087 / -0,169)."""
    try:
        v = float(val)
        fmt = f"{v:+.{decimals}f}" if signed else f"{v:.{decimals}f}"
        return fmt.replace(".", ",")
    except Exception:
        return "N/A"


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


# =============================================================================
# HỆ THỐNG CSS APPLE iOS 3D LIQUID GLASS & TACTILE ELEVATION
# =============================================================================
CUSTOM_CSS = """
<style>
    :root {
        --hl-red: #B22830;
        --hl-red-deep: #8E1D24;
        --hl-brown: #53382C;
        --hl-brown-dark: #2B1E18;
        --hl-gold: #C9A25B;
        --hl-green: #1B7F4E;
        --hl-cream: #FFF8F0;
        --glass-bg: rgba(255, 255, 255, 0.80);
        --glass-bg-strong: rgba(255, 255, 255, 0.90);
        --glass-border: rgba(255, 255, 255, 0.92);
        --spring: cubic-bezier(0.22, 1, 0.36, 1);
        --shadow-3d:
            inset 0 1px 0 rgba(255, 255, 255, 0.98),
            0 0 0 1px rgba(226, 215, 205, 0.78),
            0 6px 16px -4px rgba(83, 56, 44, 0.09),
            0 16px 32px -12px rgba(83, 56, 44, 0.13);
        --shadow-3d-hover:
            inset 0 1px 0 rgba(255, 255, 255, 1.0),
            0 0 0 1px rgba(201, 162, 91, 0.55),
            0 16px 34px -6px rgba(83, 56, 44, 0.17),
            0 28px 52px -14px rgba(178, 40, 48, 0.16);
        --shadow-red-3d:
            inset 0 1px 0 rgba(255, 255, 255, 0.42),
            0 8px 22px -4px rgba(178, 40, 48, 0.46),
            0 3px 8px rgba(83, 56, 44, 0.16);
        --shadow-red-3d-hover:
            inset 0 1px 0 rgba(255, 255, 255, 0.58),
            0 14px 30px -5px rgba(178, 40, 48, 0.58),
            0 6px 14px rgba(83, 56, 44, 0.22);
    }

    /* 1. Nền có chiều sâu ngọc trai ấm + quầng sáng thương hiệu Highlands Coffee */
    html, body, .stApp {
        font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", Arial, sans-serif !important;
        color: var(--hl-brown-dark);
    }
    .stApp {
        background:
            radial-gradient(520px circle at 12% 72%, rgba(178, 40, 48, 0.032), transparent 62%),
            radial-gradient(560px circle at 88% 68%, rgba(201, 162, 91, 0.038), transparent 60%),
            linear-gradient(180deg, #F6F2EE 0%, #FAF8F5 45%, #F5F0EA 100%) !important;
        background-attachment: fixed;
    }
    [data-testid="stHeader"] {
        height: 3.1rem !important;
        min-height: 3.1rem !important;
        background: linear-gradient(180deg, #F6F2EE 0%, rgba(246, 242, 238, 0.96) 100%) !important;
        backdrop-filter: none !important;
        -webkit-backdrop-filter: none !important;
        border-bottom: 1px solid rgba(226, 215, 205, 0.42);
    }
    [data-testid="stMainBlockContainer"],
    .main .block-container,
    .block-container {
        padding-top: 3.65rem !important;
        padding-bottom: 1.5rem !important;
        max-width: 1460px;
    }

    /* Ẩn hoàn toàn khung iframe JS 0px (0x0 hidden để script luôn thực thi tức thì) */
    iframe[height="0"], iframe[title="hl_liquid_glass_3d"] {
        position: fixed !important;
        width: 0 !important;
        height: 0 !important;
        min-height: 0 !important;
        border: 0 !important;
        opacity: 0 !important;
        pointer-events: none !important;
        visibility: hidden !important;
    }
    [data-testid="stElementContainer"]:has(iframe[height="0"]),
    [data-testid="stElementContainer"]:has(iframe[title="hl_liquid_glass_3d"]) {
        height: 0 !important;
        min-height: 0 !important;
        margin: 0 !important;
        padding: 0 !important;
        overflow: hidden !important;
    }

    /* =========================================================================
       2. SIDEBAR GỌN TRONG 1 MÀN HÌNH - APPLE SETTINGS GLASS
       ========================================================================= */
    [data-testid="stSidebar"] {
        background:
            radial-gradient(280px circle at 18% 82%, rgba(178, 40, 48, 0.030), transparent 62%),
            radial-gradient(260px circle at 85% 94%, rgba(201, 162, 91, 0.045), transparent 62%),
            linear-gradient(180deg, #FBF8F5 0%, #F5F0EA 100%) !important;
        backdrop-filter: blur(20px) saturate(150%);
        -webkit-backdrop-filter: blur(20px) saturate(150%);
        border-right: 1px solid rgba(255, 255, 255, 0.90);
        box-shadow: 4px 0 26px -6px rgba(83, 56, 44, 0.09);
    }
    [data-testid="stSidebarContent"] {
        padding-top: 0.75rem !important;
        padding-bottom: 0.85rem !important;
    }
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        gap: 0.42rem !important;
    }
    [data-testid="stSidebar"] label[data-testid="stWidgetLabel"] p {
        font-size: 0.78rem !important;
        font-weight: 700 !important;
        color: #5C4B42 !important;
        margin-bottom: 0.1rem !important;
    }
    /* Khối Logo đầu Sidebar */
    .sb-brand {
        display: flex;
        align-items: center;
        gap: 0.72rem;
        padding: 0.15rem 0 0.45rem 0;
    }
    .sb-logo-box {
        width: 42px;
        height: 42px;
        flex-shrink: 0;
        border-radius: 13px;
        background: linear-gradient(135deg, #D1343D 0%, #B22830 56%, #881B22 100%);
        display: flex;
        align-items: center;
        justify-content: center;
        border: 1px solid rgba(255, 255, 255, 0.35);
        box-shadow:
            inset 0 1px 0 rgba(255, 255, 255, 0.42),
            0 6px 14px -3px rgba(178, 40, 48, 0.45);
    }
    .sb-brand-title {
        font-size: 1.02rem;
        font-weight: 800;
        color: #2B1E18;
        line-height: 1.18;
        letter-spacing: -0.2px;
    }
    .sb-brand-sub {
        font-size: 0.76rem;
        font-weight: 600;
        color: #7A6960;
        margin-top: 0.08rem;
    }
    /* Tiêu đề nhóm Sidebar kèm nhãn pill bên phải */
    .sb-sec-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-top: 0.45rem;
        margin-bottom: 0.22rem;
    }
    .sb-sec-title {
        font-size: 0.71rem;
        font-weight: 800;
        letter-spacing: 0.75px;
        text-transform: uppercase;
        color: #7A685E;
    }
    .sb-scope-pill {
        font-size: 0.70rem;
        font-weight: 750;
        padding: 0.12rem 0.52rem;
        border-radius: 999px;
        background: rgba(178, 40, 48, 0.10);
        color: var(--hl-red);
        border: 1px solid rgba(178, 40, 48, 0.18);
    }

    /* 2 thẻ trắng bo tròn cho 2 công tắc Kiểm soát chất lượng ở Sidebar */
    [data-testid="stSidebar"] [class*="st-key-sb_card_"] {
        background: rgba(255, 255, 255, 0.88) !important;
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(255, 255, 255, 0.96) !important;
        border-radius: 15px !important;
        padding: 0.48rem 0.68rem !important;
        box-shadow:
            inset 0 1px 0 #FFFFFF,
            0 0 0 1px rgba(226, 215, 205, 0.75),
            0 4px 10px -3px rgba(83, 56, 44, 0.08) !important;
        transition: transform 0.24s var(--spring), box-shadow 0.24s var(--spring) !important;
    }
    [data-testid="stSidebar"] [class*="st-key-sb_card_"]:hover {
        transform: translateY(-2px);
        box-shadow:
            inset 0 1px 0 #FFFFFF,
            0 0 0 1px rgba(201, 162, 91, 0.50),
            0 8px 18px -5px rgba(83, 56, 44, 0.13) !important;
    }
    [data-testid="stSidebar"] [class*="st-key-sb_card_"] [data-testid="stHorizontalBlock"] {
        align-items: center !important;
        gap: 0.25rem !important;
    }
    [data-testid="stSidebar"] [class*="st-key-sb_card_"] [data-testid="stCheckbox"] {
        display: flex !important;
        justify-content: flex-end !important;
    }
    .sb-tgl-title {
        font-size: 0.80rem;
        font-weight: 750;
        color: #2B1E18;
        line-height: 1.22;
    }
    .sb-tgl-sub {
        font-size: 0.70rem;
        color: #7A6960;
        line-height: 1.25;
        margin-top: 0.08rem;
    }

    /* Công tắc st.toggle kiểu iPhone iOS màu Đỏ Highlands khi BẬT */
    [data-testid="stSidebar"] [data-testid="stCheckbox"] label > div:first-of-type,
    [data-testid="stSidebar"] label[data-baseweb="checkbox"] > div:first-child {
        border-radius: 999px !important;
        box-shadow: inset 0 1px 3px rgba(83, 56, 44, 0.22);
        transition: all 0.25s var(--spring) !important;
    }
    [data-testid="stSidebar"] [data-testid="stCheckbox"][data-selected] label > div:first-of-type,
    [data-testid="stSidebar"] [data-testid="stCheckbox"] label[data-selected] > div:first-of-type,
    [data-testid="stSidebar"] label[data-baseweb="checkbox"]:has(input:checked) > div:first-child {
        background-color: var(--hl-red) !important;
        box-shadow: inset 0 1px 2px rgba(0, 0, 0, 0.12), 0 0 0 3px rgba(178, 40, 48, 0.16) !important;
    }
    [data-testid="stSidebar"] [data-testid="stCheckbox"] label > div:first-of-type > div {
        background-color: #FFFFFF !important;
        box-shadow: 0 1px 3px rgba(43, 30, 24, 0.28);
    }

    /* Hộp kính xanh ngọc nhạt Độ tin cậy Dữ liệu & AI cuối Sidebar */
    .trust-pill {
        position: relative;
        overflow: hidden;
        background: linear-gradient(155deg, rgba(235, 250, 242, 0.88) 0%, rgba(255, 255, 255, 0.84) 100%);
        backdrop-filter: blur(16px) saturate(150%);
        -webkit-backdrop-filter: blur(16px) saturate(150%);
        border: 1px solid rgba(167, 243, 208, 0.90);
        border-radius: 16px;
        padding: 0.68rem 0.80rem;
        margin-top: 0.35rem;
        font-size: 0.74rem;
        color: #1E3A2F;
        line-height: 1.44;
        box-shadow:
            inset 0 1px 0 rgba(255, 255, 255, 0.96),
            0 6px 16px -6px rgba(27, 127, 78, 0.15);
        transition: transform 0.26s var(--spring), box-shadow 0.26s var(--spring);
    }
    .trust-pill:hover {
        transform: translateY(-3px);
        box-shadow:
            inset 0 1px 0 #FFFFFF,
            0 12px 24px -8px rgba(27, 127, 78, 0.22);
    }
    .trust-pill-title {
        font-size: 0.76rem;
        font-weight: 800;
        color: #166534;
        margin-bottom: 0.26rem;
        display: flex;
        align-items: center;
        gap: 0.32rem;
    }

    /* Ô chọn Selectbox / Input kính mờ bo tròn mềm */
    [data-baseweb="select"] > div, [data-baseweb="input"] > div {
        background: rgba(255, 255, 255, 0.92) !important;
        border-radius: 12px !important;
        border: 1px solid rgba(218, 207, 196, 0.95) !important;
        box-shadow: inset 0 1px 2px rgba(83, 56, 44, 0.04), 0 2px 6px -2px rgba(83, 56, 44, 0.06);
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }
    [data-baseweb="select"] > div:focus-within, [data-baseweb="input"] > div:focus-within {
        border-color: var(--hl-red) !important;
        box-shadow: 0 0 0 3px rgba(178, 40, 48, 0.13) !important;
    }

    /* =========================================================================
       3. HERO BANNER 2 CỘT TRÁI / PHẢI - LIQUID GLASS 3D
       ========================================================================= */
    .hl-banner {
        position: relative;
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1.25rem;
        flex-wrap: wrap;
        background:
            radial-gradient(480px circle at 8% 0%, rgba(255, 255, 255, 0.24), transparent 58%),
            radial-gradient(360px circle at 92% 100%, rgba(201, 162, 91, 0.26), transparent 60%),
            linear-gradient(110deg, #C42B34 0%, #B22830 42%, #53382C 100%);
        color: #FFFFFF;
        padding: 1.25rem 1.60rem;
        border-radius: 22px;
        margin-bottom: 0.95rem;
        border: 1px solid rgba(255, 255, 255, 0.30);
        box-shadow:
            inset 0 1px 0 rgba(255, 255, 255, 0.45),
            0 12px 28px -6px rgba(178, 40, 48, 0.34),
            0 22px 46px -16px rgba(83, 56, 44, 0.30);
        transition: transform 0.30s var(--spring), box-shadow 0.30s var(--spring);
    }
    .hl-banner:hover {
        transform: translateY(-2px);
        box-shadow:
            inset 0 1px 0 rgba(255, 255, 255, 0.55),
            0 16px 36px -6px rgba(178, 40, 48, 0.40),
            0 26px 52px -16px rgba(83, 56, 44, 0.34);
    }
    .hl-banner-left {
        flex: 1 1 540px;
        min-width: 280px;
    }
    .hl-banner-eyebrow {
        font-size: 0.72rem;
        font-weight: 750;
        letter-spacing: 1.05px;
        text-transform: uppercase;
        color: rgba(255, 232, 224, 0.92);
        margin-bottom: 0.28rem;
    }
    .hl-banner h1 {
        margin: 0;
        font-size: 1.38rem;
        font-weight: 850;
        color: #FFFFFF;
        letter-spacing: -0.25px;
        line-height: 1.24;
        text-shadow: 0 1px 2px rgba(43, 30, 24, 0.24);
    }
    .hl-banner-sub {
        margin: 0.30rem 0 0 0;
        font-size: 0.88rem;
        color: #FFF2ED;
        font-weight: 500;
    }
    .hl-banner-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.48rem;
        justify-content: flex-end;
        align-items: center;
        flex: 0 1 auto;
    }
    .hl-glass-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.34rem;
        padding: 0.40rem 0.82rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        color: #FFFFFF;
        background: rgba(255, 255, 255, 0.17);
        backdrop-filter: blur(12px) saturate(140%);
        -webkit-backdrop-filter: blur(12px) saturate(140%);
        border: 1px solid rgba(255, 255, 255, 0.34);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.32), 0 4px 12px rgba(43, 30, 24, 0.14);
        white-space: nowrap;
    }

    /* =========================================================================
       4. THANH 4 TAB KIỂU iOS SEGMENTED CONTROL - TAB ĐANG CHỌN ĐỎ HIGHLANDS
       ========================================================================= */
    [data-testid="stTabs"] [role="tablist"],
    .stTabs [data-baseweb="tab-list"] {
        display: flex !important;
        width: 100% !important;
        gap: 6px !important;
        background: rgba(255, 255, 255, 0.74) !important;
        backdrop-filter: blur(18px) saturate(160%);
        -webkit-backdrop-filter: blur(18px) saturate(160%);
        border-radius: 18px !important;
        padding: 6px !important;
        border: 1px solid rgba(255, 255, 255, 0.92) !important;
        box-shadow:
            inset 0 2px 5px rgba(83, 56, 44, 0.08),
            0 0 0 1px rgba(226, 215, 205, 0.75),
            0 8px 20px -8px rgba(83, 56, 44, 0.12) !important;
        margin-bottom: 0.95rem !important;
    }
    [data-testid="stTabs"] [role="tablist"]::after,
    [data-testid="stTabs"] .react-aria-SelectionIndicator,
    .stTabs [data-baseweb="tab-highlight"],
    .stTabs [data-baseweb="tab-border"] {
        display: none !important;
    }
    [data-testid="stTab"],
    .stTabs [data-baseweb="tab"] {
        flex: 1 1 0% !important;
        justify-content: center !important;
        text-align: center !important;
        height: auto !important;
        padding: 0.62rem 0.90rem !important;
        border-radius: 14px !important;
        color: var(--hl-brown) !important;
        background: transparent !important;
        border: 1px solid transparent !important;
        transition: all 0.28s var(--spring) !important;
    }
    [data-testid="stTab"] p,
    .stTabs [data-baseweb="tab"] p {
        font-weight: 750 !important;
        font-size: 0.92rem !important;
        color: inherit !important;
        margin: 0 !important;
    }
    [data-testid="stTab"]:hover,
    [data-testid="stTab"][data-hovered],
    .stTabs [data-baseweb="tab"]:hover {
        background: rgba(255, 255, 255, 0.85) !important;
        color: var(--hl-red) !important;
        transform: translateY(-1px);
    }
    [data-testid="stTab"][data-selected],
    [data-testid="stTab"][aria-selected="true"],
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, #C72E37 0%, #B22830 55%, #8E1D24 100%) !important;
        color: #FFFFFF !important;
        border: 1px solid rgba(255, 224, 224, 0.42) !important;
        box-shadow: var(--shadow-red-3d) !important;
        transform: translateY(-1px);
    }
    [data-testid="stTab"][data-selected] p,
    [data-testid="stTab"][aria-selected="true"] p,
    [data-testid="stTab"][data-selected] span,
    [data-testid="stTab"][aria-selected="true"] span,
    .stTabs [data-baseweb="tab"][aria-selected="true"] p {
        color: #FFFFFF !important;
        font-weight: 800 !important;
    }

    /* =========================================================================
       5. 5 THẺ KPI CHUẨN APPLE + TOP 3 KHẨN CẤP + THẺ CON MINTO / KIẾN TRÚC
       ========================================================================= */
    .kpi-card, .top3-card, .minto-subcard, .arch-subcard, .spam-alert {
        position: relative;
        overflow: hidden;
        background: var(--glass-bg-strong);
        backdrop-filter: blur(18px) saturate(160%);
        -webkit-backdrop-filter: blur(18px) saturate(160%);
        border: 1px solid var(--glass-border);
        border-radius: 20px;
        box-shadow: var(--shadow-3d);
        transform-style: preserve-3d;
        will-change: transform, box-shadow;
        transition: transform 0.28s var(--spring), box-shadow 0.28s var(--spring), border-color 0.28s ease;
    }
    /* Vệt sáng kính phản hồi tọa độ con trỏ chuột (--mx, --my) */
    .kpi-card::before, .top3-card::before, .minto-subcard::before, .arch-subcard::before,
    .spam-alert::before, [data-testid="stMetric"]::before {
        content: "";
        position: absolute;
        inset: 0;
        pointer-events: none;
        border-radius: inherit;
        background: radial-gradient(
            260px circle at var(--mx, 50%) var(--my, 15%),
            rgba(255, 255, 255, 0.68),
            rgba(201, 162, 91, 0.10) 44%,
            transparent 72%
        );
        opacity: 0;
        transition: opacity 0.24s ease;
        z-index: 0;
    }
    .kpi-card:hover::before, .top3-card:hover::before, .minto-subcard:hover::before,
    .arch-subcard:hover::before, .spam-alert:hover::before, [data-testid="stMetric"]:hover::before {
        opacity: 1;
    }
    .kpi-card > *, .top3-card > *, .minto-subcard > *, .arch-subcard > *, .spam-alert > * {
        position: relative;
        z-index: 1;
    }

    /* 5 Thẻ KPI chuẩn Apple (KHÔNG vạch dọc dày bên trái) */
    .kpi-card {
        padding: 1.02rem 1.08rem;
        min-height: 158px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .kpi-card:hover, .top3-card:hover, .minto-subcard:hover, .arch-subcard:hover {
        transform: translateY(-6px) scale(1.016);
        box-shadow: var(--shadow-3d-hover);
        border-color: rgba(255, 255, 255, 1.0);
    }
    .kpi-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.45rem;
        margin-bottom: 0.42rem;
    }
    .kpi-label {
        font-size: 0.80rem;
        font-weight: 750;
        color: #6E5D54;
        line-height: 1.25;
    }
    .kpi-icon {
        width: 34px;
        height: 34px;
        border-radius: 11px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 1.02rem;
        flex-shrink: 0;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.78);
    }
    .kpi-icon.amber { background: #FEF3C7; color: #B45309; }
    .kpi-icon.rose  { background: #FEE2E2; color: #B22830; }
    .kpi-icon.green { background: #DCFCE7; color: #1B7F4E; }
    .kpi-icon.brown { background: #F3EBE5; color: #53382C; }

    .kpi-value {
        font-size: 1.62rem;
        font-weight: 850;
        line-height: 1.12;
        letter-spacing: -0.45px;
        margin-bottom: 0.40rem;
    }
    .kpi-value.brown { color: #3B241A; }
    .kpi-value.red   { color: var(--hl-red); }
    .kpi-value.green { color: var(--hl-green); }

    .kpi-pill {
        display: inline-block;
        width: fit-content;
        padding: 0.18rem 0.62rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 750;
        margin-bottom: 0.36rem;
    }
    .kpi-pill.pink  { background: #FDECEC; color: #B22830; border: 1px solid rgba(178, 40, 48, 0.14); }
    .kpi-pill.amber { background: #FEF3C7; color: #92400E; border: 1px solid rgba(201, 162, 91, 0.25); }
    .kpi-pill.green { background: #E6F6EE; color: #1B7F4E; border: 1px solid rgba(27, 127, 78, 0.18); }

    .kpi-sub {
        font-size: 0.76rem;
        color: #6B5B53;
        line-height: 1.32;
        font-weight: 500;
    }

    /* Hộp Tóm tắt Điều hành Minto (Lưới 3 thẻ con ngang) */
    .minto-shell {
        background: linear-gradient(135deg, rgba(255, 249, 242, 0.90) 0%, rgba(255, 255, 255, 0.84) 100%);
        backdrop-filter: blur(18px) saturate(160%);
        -webkit-backdrop-filter: blur(18px) saturate(160%);
        border: 1px solid rgba(255, 255, 255, 0.94);
        border-radius: 20px;
        padding: 1.05rem 1.20rem;
        margin: 0.95rem 0 1.05rem 0;
        box-shadow: var(--shadow-3d);
    }
    .minto-shell-title {
        font-size: 0.96rem;
        font-weight: 850;
        color: var(--hl-brown-dark);
        margin-bottom: 0.75rem;
        display: flex;
        align-items: center;
        gap: 0.45rem;
    }
    .minto-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.85rem;
    }
    .minto-subcard {
        border-radius: 14px;
        padding: 0.85rem 0.96rem;
        background: rgba(255, 255, 255, 0.94);
        box-shadow:
            inset 0 1px 0 #FFFFFF,
            0 0 0 1px rgba(232, 222, 212, 0.82),
            0 4px 12px -4px rgba(83, 56, 44, 0.08);
    }
    .minto-sub-head {
        font-size: 0.84rem;
        font-weight: 800;
        color: var(--hl-red);
        margin-bottom: 0.32rem;
        line-height: 1.3;
    }
    .minto-sub-body {
        font-size: 0.82rem;
        color: #3D2E27;
        line-height: 1.46;
    }

    /* Hộp Kiến trúc 3 Lớp Tab 4 (Lưới 3 thẻ con ngang) */
    .arch-shell {
        background: rgba(255, 255, 255, 0.82);
        backdrop-filter: blur(18px) saturate(160%);
        -webkit-backdrop-filter: blur(18px) saturate(160%);
        border: 1px solid rgba(255, 255, 255, 0.95);
        border-radius: 20px;
        padding: 1.05rem 1.20rem;
        margin-bottom: 1.0rem;
        box-shadow: var(--shadow-3d);
    }
    .arch-shell-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-bottom: 0.78rem;
    }
    .arch-shell-title {
        font-size: 0.98rem;
        font-weight: 850;
        color: var(--hl-brown-dark);
    }
    .arch-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.85rem;
    }
    .arch-subcard {
        border-radius: 15px;
        padding: 0.88rem 0.98rem;
        background: rgba(255, 255, 255, 0.95);
    }
    .arch-sub-title {
        font-size: 0.86rem;
        font-weight: 800;
        color: var(--hl-brown);
        margin-bottom: 0.30rem;
    }
    .arch-sub-body {
        font-size: 0.81rem;
        color: #4A3B33;
        line-height: 1.45;
    }

    /* Top 3 Cửa hàng Khẩn cấp Trang 3 (Bỏ vạch dày trên đỉnh) */
    .section-head-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.6rem;
        margin: 0.15rem 0 0.75rem 0;
    }
    .section-head-title {
        font-size: 1.12rem;
        font-weight: 850;
        color: var(--hl-brown-dark);
        letter-spacing: -0.2px;
    }
    .badge-fast-green {
        display: inline-flex;
        align-items: center;
        gap: 0.32rem;
        padding: 0.30rem 0.78rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 750;
        background: #E6F6EE;
        color: #1B7F4E;
        border: 1px solid rgba(27, 127, 78, 0.22);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.85);
    }
    .top3-card {
        padding: 1.02rem 1.12rem;
        min-height: 152px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .top3-row-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.45rem;
        margin-bottom: 0.45rem;
    }
    .urgent-pill {
        display: inline-block;
        padding: 0.20rem 0.66rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 800;
        color: #FFFFFF;
        letter-spacing: 0.15px;
    }
    .urgent-pill.red   { background: linear-gradient(135deg, #CC2E38 0%, #B22830 100%); box-shadow: 0 3px 10px -2px rgba(178, 40, 48, 0.45); }
    .urgent-pill.amber { background: linear-gradient(135deg, #EA8C1E 0%, #D97706 100%); box-shadow: 0 3px 10px -2px rgba(217, 119, 6, 0.42); }
    .top3-region {
        font-size: 0.76rem;
        font-weight: 700;
        color: #7A6960;
    }
    .top3-name {
        font-size: 1.02rem;
        font-weight: 850;
        color: #2B1E18;
        margin-bottom: 0.34rem;
        line-height: 1.28;
    }
    .top3-stats {
        font-size: 0.82rem;
        color: #4B3D36;
        margin-bottom: 0.32rem;
    }
    .top3-pain {
        font-size: 0.80rem;
        font-weight: 750;
        color: var(--hl-red);
        line-height: 1.35;
    }

    .spam-alert {
        background: linear-gradient(135deg, rgba(255, 251, 235, 0.92) 0%, rgba(255, 255, 255, 0.88) 100%);
        border: 1px solid rgba(201, 162, 91, 0.45);
        border-radius: 18px;
        padding: 0.82rem 1.08rem;
        margin: 0.55rem 0 0.85rem 0;
        font-size: 0.86rem;
        color: var(--hl-brown);
    }

    /* =========================================================================
       6. THẺ BIỂU ĐỒ 3D KÍNH TRẮNG (TIÊU ĐỀ + PHỤ ĐỀ + NHÃN PILL GÓC PHẢI)
       CHỈ nhấc thẳng translateY(-4px) - TUYỆT ĐỐI 0 rotateX/rotateY!
       ========================================================================= */
    [class*="st-key-card_"] {
        background: var(--glass-bg-strong) !important;
        backdrop-filter: blur(18px) saturate(160%);
        -webkit-backdrop-filter: blur(18px) saturate(160%);
        border: 1px solid rgba(255, 255, 255, 0.95) !important;
        border-radius: 20px !important;
        padding: 1.0rem 1.15rem 0.72rem 1.15rem !important;
        box-shadow: var(--shadow-3d) !important;
        transition: transform 0.28s var(--spring), box-shadow 0.28s var(--spring), border-color 0.24s ease !important;
        margin-bottom: 0.85rem !important;
    }
    [class*="st-key-card_"]:hover {
        transform: translateY(-4px);
        box-shadow: var(--shadow-3d-hover) !important;
        border-color: rgba(201, 162, 91, 0.48) !important;
    }
    /* Bỏ khung lặp của stPlotlyChart / stDataFrame khi đã nằm bên trong thẻ kính card_* */
    [class*="st-key-card_"] [data-testid="stPlotlyChart"],
    [class*="st-key-card_"] [data-testid="stDataFrame"] {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding: 0 !important;
        transform: none !important;
    }
    /* Khi biểu đồ/bảng đứng độc lập ngoài card_*: vẫn có khung kính nổi & chỉ nhấc thẳng */
    [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {
        background: var(--glass-bg-strong);
        border: 1px solid rgba(255, 255, 255, 0.94);
        border-radius: 20px;
        padding: 10px 12px 6px 12px;
        box-shadow: var(--shadow-3d);
        transition: transform 0.28s var(--spring), box-shadow 0.28s var(--spring);
    }
    [data-testid="stPlotlyChart"]:hover, [data-testid="stDataFrame"]:hover {
        transform: translateY(-4px);
        box-shadow: var(--shadow-3d-hover);
    }

    /* Đầu thẻ biểu đồ: Tiêu đề + phụ đề trái | Nhãn pill pastel góc phải */
    .chart-card-head {
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        gap: 0.75rem;
        margin-bottom: 0.35rem;
    }
    .chart-card-title {
        font-size: 0.98rem;
        font-weight: 800;
        color: #2B1E18;
        line-height: 1.28;
        letter-spacing: -0.15px;
    }
    .chart-card-sub {
        font-size: 0.78rem;
        color: #6F5E55;
        margin-top: 0.14rem;
        line-height: 1.34;
    }
    .chart-pill {
        flex-shrink: 0;
        padding: 0.22rem 0.68rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 800;
        white-space: nowrap;
    }
    .chart-pill.red   { background: #FDECEC; color: #B22830; border: 1px solid rgba(178, 40, 48, 0.16); }
    .chart-pill.amber { background: #FEF3C7; color: #92400E; border: 1px solid rgba(201, 162, 91, 0.28); }
    .chart-pill.green { background: #E6F6EE; color: #1B7F4E; border: 1px solid rgba(27, 127, 78, 0.20); }
    .chart-pill.brown { background: #F3EBE5; color: #53382C; border: 1px solid rgba(83, 56, 44, 0.16); }

    /* Hộp câu trả lời AI Agent Tab 4 */
    [class*="st-key-chat_card_"] {
        background: rgba(255, 255, 255, 0.88) !important;
        backdrop-filter: blur(18px) saturate(160%);
        -webkit-backdrop-filter: blur(18px) saturate(160%);
        border: 1px solid rgba(255, 255, 255, 0.96) !important;
        border-radius: 20px !important;
        padding: 1.05rem 1.20rem !important;
        box-shadow: var(--shadow-3d) !important;
        transition: transform 0.28s var(--spring), box-shadow 0.28s var(--spring) !important;
        margin-bottom: 0.85rem !important;
    }
    [class*="st-key-chat_card_"]:hover {
        box-shadow: var(--shadow-3d-hover) !important;
    }

    /* 6 Thẻ st.metric Trang 3 */
    [data-testid="stMetric"] {
        position: relative;
        overflow: hidden;
        background: var(--glass-bg-strong);
        backdrop-filter: blur(18px) saturate(160%);
        -webkit-backdrop-filter: blur(18px) saturate(160%);
        border: 1px solid var(--glass-border);
        border-radius: 18px;
        padding: 0.78rem 0.92rem !important;
        box-shadow: var(--shadow-3d);
        transform-style: preserve-3d;
        transition: transform 0.28s var(--spring), box-shadow 0.28s var(--spring);
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-6px) scale(1.015);
        box-shadow: var(--shadow-3d-hover);
    }
    [data-testid="stMetricLabel"] { color: #6E5D54 !important; font-weight: 700 !important; }
    [data-testid="stMetricValue"] { color: #2B1E18 !important; font-weight: 850 !important; }

    /* Form & Expander kính mờ */
    [data-testid="stForm"] {
        background: rgba(255, 255, 255, 0.86) !important;
        backdrop-filter: blur(16px) saturate(155%);
        -webkit-backdrop-filter: blur(16px) saturate(155%);
        border: 1px solid rgba(255, 255, 255, 0.95) !important;
        border-radius: 18px !important;
        padding: 0.85rem 1.0rem !important;
        box-shadow: var(--shadow-3d) !important;
    }
    [data-testid="stExpander"] {
        background: rgba(255, 255, 255, 0.82);
        border: 1px solid rgba(226, 215, 205, 0.85) !important;
        border-radius: 15px !important;
        box-shadow: inset 0 1px 0 #FFFFFF, 0 4px 12px -4px rgba(83, 56, 44, 0.08);
        overflow: hidden;
    }

    /* Bộ chọn st.radio dạng viên thuốc (Pill) 3D */
    [data-testid="stRadioGroup"],
    [data-testid="stRadio"] div[role="radiogroup"] {
        gap: 0.42rem !important;
        flex-wrap: wrap !important;
    }
    [data-testid="stRadioOption"],
    [data-testid="stRadio"] div[role="radiogroup"] > label {
        background: rgba(255, 255, 255, 0.82) !important;
        border: 1px solid rgba(255, 255, 255, 0.95) !important;
        border-radius: 999px !important;
        padding: 0.28rem 0.82rem !important;
        box-shadow:
            inset 0 1px 0 #FFFFFF,
            0 0 0 1px rgba(228, 218, 208, 0.82),
            0 3px 10px -3px rgba(83, 56, 44, 0.08) !important;
        transition: all 0.24s var(--spring) !important;
        cursor: pointer;
    }
    [data-testid="stRadioOption"]:hover,
    [data-testid="stRadioOption"][data-hovered],
    [data-testid="stRadio"] div[role="radiogroup"] > label:hover {
        transform: translateY(-2px);
        background: #FFFFFF !important;
        box-shadow:
            inset 0 1px 0 #FFFFFF,
            0 0 0 1px rgba(201, 162, 91, 0.55),
            0 6px 14px -4px rgba(83, 56, 44, 0.14) !important;
    }
    [data-testid="stRadioOption"][data-selected],
    [data-testid="stRadioOption"]:has(input:checked),
    [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {
        background: linear-gradient(180deg, #FFF7F5 0%, #FDECEB 100%) !important;
        border-color: rgba(178, 40, 48, 0.42) !important;
        box-shadow:
            inset 0 1px 0 rgba(255, 255, 255, 0.95),
            0 4px 12px -3px rgba(178, 40, 48, 0.20) !important;
    }

    /* =========================================================================
       7. NÚT BẤM KÍNH NỔI 3D + ÁNH KÍNH LƯỚT (SHEEN) + NÚT BẪY & NÚT GỬI ĐỎ
       ========================================================================= */
    [data-testid="stButton"] button, [data-testid="stDownloadButton"] button {
        position: relative;
        overflow: hidden;
        background: linear-gradient(180deg, rgba(255, 255, 255, 0.96) 0%, rgba(250, 245, 240, 0.88) 100%) !important;
        backdrop-filter: blur(14px) saturate(150%);
        -webkit-backdrop-filter: blur(14px) saturate(150%);
        color: #3B241A !important;
        font-weight: 700 !important;
        border: 1px solid rgba(255, 255, 255, 0.96) !important;
        border-radius: 16px !important;
        padding: 0.55rem 0.95rem !important;
        box-shadow:
            inset 0 1px 0 #FFFFFF,
            0 0 0 1px rgba(226, 215, 205, 0.88),
            0 6px 14px -4px rgba(83, 56, 44, 0.12),
            0 2px 5px rgba(83, 56, 44, 0.06) !important;
        transition: transform 0.24s var(--spring), box-shadow 0.24s var(--spring), border-color 0.24s ease !important;
    }
    [data-testid="stButton"] button::after, [data-testid="stDownloadButton"] button::after,
    [data-testid="stFormSubmitButton"] button::after {
        content: "";
        position: absolute;
        top: -20%;
        left: -135%;
        width: 65%;
        height: 140%;
        background: linear-gradient(105deg, transparent 0%, rgba(255, 255, 255, 0.68) 48%, transparent 100%);
        transform: skewX(-22deg);
        transition: left 0.56s var(--spring);
        pointer-events: none;
    }
    [data-testid="stButton"] button:hover, [data-testid="stDownloadButton"] button:hover {
        transform: translateY(-4px) scale(1.015);
        color: var(--hl-red) !important;
        border-color: rgba(201, 162, 91, 0.65) !important;
        box-shadow:
            inset 0 1px 0 #FFFFFF,
            0 0 0 1px rgba(201, 162, 91, 0.55),
            0 12px 24px -5px rgba(83, 56, 44, 0.18),
            0 4px 10px -2px rgba(178, 40, 48, 0.13) !important;
    }
    [data-testid="stButton"] button:hover::after, [data-testid="stDownloadButton"] button:hover::after,
    [data-testid="stFormSubmitButton"] button:hover::after {
        left: 145%;
    }
    [data-testid="stButton"] button:active, [data-testid="stDownloadButton"] button:active,
    [data-testid="stFormSubmitButton"] button:active {
        transform: translateY(1px) scale(0.985) !important;
        box-shadow: inset 0 2px 4px rgba(83, 56, 44, 0.16), 0 2px 6px rgba(83, 56, 44, 0.10) !important;
    }

    /* Nút #6 Câu hỏi bẫy (.st-key-demo_q_5 / .hl-trap-btn) & Nút Gửi câu hỏi: ĐỎ HIGHLANDS 3D NGUYÊN KHỐI */
    .st-key-demo_q_5 button,
    [data-testid="stButton"] button.hl-trap-btn,
    [data-testid="stFormSubmitButton"] button {
        position: relative;
        overflow: hidden;
        background:
            radial-gradient(200px circle at 18% 0%, rgba(255, 255, 255, 0.28), transparent 65%),
            linear-gradient(135deg, #CE333D 0%, #B22830 56%, #881C22 100%) !important;
        color: #FFFFFF !important;
        font-weight: 800 !important;
        border: 1px solid rgba(255, 224, 224, 0.52) !important;
        border-radius: 16px !important;
        padding: 0.55rem 1.05rem !important;
        box-shadow: var(--shadow-red-3d) !important;
        transition: transform 0.24s var(--spring), box-shadow 0.24s var(--spring) !important;
    }
    .st-key-demo_q_5 button p,
    [data-testid="stButton"] button.hl-trap-btn p,
    [data-testid="stFormSubmitButton"] button p {
        color: #FFFFFF !important;
        font-weight: 800 !important;
    }
    .st-key-demo_q_5 button:hover,
    [data-testid="stButton"] button.hl-trap-btn:hover,
    [data-testid="stFormSubmitButton"] button:hover {
        transform: translateY(-4px) scale(1.016);
        color: #FFFFFF !important;
        border-color: rgba(255, 240, 215, 0.85) !important;
        box-shadow: var(--shadow-red-3d-hover) !important;
    }

    /* Nút Đặt lại bộ lọc ở Sidebar: viên thuốc kính trắng gọn */
    [data-testid="stSidebar"] [data-testid="stButton"] button {
        border-radius: 999px !important;
        padding: 0.42rem 0.85rem !important;
        font-size: 0.81rem !important;
    }

    @media (max-width: 1120px) {
        .minto-grid, .arch-grid {
            grid-template-columns: 1fr;
        }
    }
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            transition-duration: 0.01ms !important;
            animation-duration: 0.01ms !important;
        }
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def inject_liquid_glass_3d_js() -> None:
    """Nhúng JS siêu nhẹ tạo nghiêng 3D (±3.5deg) + vệt sáng phản hồi chuột cho thẻ & nút bấm.
    TUYỆT ĐỐI bảo vệ [data-testid='stPlotlyChart'], [data-testid='stDataFrame'] và thẻ chart card_*."""
    js_html = """<!doctype html>
<html><head><style>html,body{margin:0;padding:0;height:0;overflow:hidden;background:transparent;}</style></head>
<body><script>
(function() {
  try {
    var doc = window.parent && window.parent.document;
    if (!doc || !doc.body) return;

    var reduceMotion = window.parent.matchMedia &&
      window.parent.matchMedia('(prefers-reduced-motion: reduce)').matches;

    var TILT_SELECTORS = [
      '.kpi-card',
      '.top3-card',
      '.minto-subcard',
      '.arch-subcard',
      '.spam-alert',
      '.trust-pill',
      '[data-testid="stMetric"]',
      '[data-testid="stButton"] button',
      '[data-testid="stDownloadButton"] button',
      '[data-testid="stFormSubmitButton"] button',
      '[class*="st-key-chat_card_"]'
    ].join(',');

    function isProtectedVisual(el) {
      if (!el) return true;
      if (el.matches('[data-testid="stPlotlyChart"], [data-testid="stDataFrame"], [class*="st-key-card_"]')) return true;
      if (el.closest('[data-testid="stPlotlyChart"], [data-testid="stDataFrame"]')) return true;
      if (el.querySelector && el.querySelector('[data-testid="stPlotlyChart"], [data-testid="stDataFrame"]')) return true;
      return false;
    }

    function bindAll() {
      var btns = doc.querySelectorAll('[data-testid="stButton"] button');
      for (var b = 0; b < btns.length; b++) {
        var txt = (btns[b].innerText || btns[b].textContent || '');
        if (txt.indexOf('ngoài phạm vi') !== -1 || txt.indexOf('doanh thu thực tế') !== -1 || txt.indexOf('Mẫu 5%') !== -1) {
          btns[b].classList.add('hl-trap-btn');
        }
      }

      if (reduceMotion) return;

      var nodes = doc.querySelectorAll(TILT_SELECTORS);
      for (var i = 0; i < nodes.length; i++) {
        var el = nodes[i];
        if (el.dataset.hl3dBound === '1' || isProtectedVisual(el)) continue;
        el.dataset.hl3dBound = '1';

        (function(target) {
          var isWide = target.matches('.spam-alert, [class*="st-key-chat_card_"]');
          var maxDeg = isWide ? 1.5 : 3.5;
          var liftZ = isWide ? 4 : 10;

          target.addEventListener('mousemove', function(e) {
            var rect = target.getBoundingClientRect();
            if (!rect.width || !rect.height) return;
            var x = e.clientX - rect.left;
            var y = e.clientY - rect.top;
            var px = (x / rect.width) - 0.5;
            var py = (y / rect.height) - 0.5;
            var rotY = (px * 2 * maxDeg).toFixed(2);
            var rotX = (-py * 2 * maxDeg).toFixed(2);
            target.style.setProperty('--mx', Math.round((x / rect.width) * 100) + '%');
            target.style.setProperty('--my', Math.round((y / rect.height) * 100) + '%');
            target.style.transform =
              'perspective(1000px) rotateX(' + rotX + 'deg) rotateY(' + rotY + 'deg) translateZ(' + liftZ + 'px) translateY(-6px)';
          }, { passive: true });

          target.addEventListener('mouseleave', function() {
            target.style.transform = '';
          }, { passive: true });
        })(el);
      }
    }

    bindAll();
    if (!window.parent.__hlLiquidGlassObserver) {
      var rafId = null;
      var obs = new MutationObserver(function() {
        if (rafId) return;
        rafId = window.parent.requestAnimationFrame(function() {
          rafId = null;
          bindAll();
        });
      });
      obs.observe(doc.body, { childList: true, subtree: true });
      window.parent.__hlLiquidGlassObserver = obs;
    }
  } catch (err) {
    // An toàn trong môi trường headless / AppTest
  }
})();
</script></body></html>"""
    if hasattr(st, "iframe"):
        st.iframe(js_html, width=1, height=1, alt="hl_liquid_glass_3d")
    else:
        components.html(js_html, height=0, width=0)


# =============================================================================
# CÁC HÀM DỰNG THÀNH PHẦN GIAO DIỆN & BỐ CỤC PLOTLY
# =============================================================================
H_LEGEND = dict(
    orientation="h",
    y=1.02,
    yanchor="bottom",
    x=0.0,
    xanchor="left",
    bgcolor="rgba(255,255,255,0)",
    font=dict(size=11.5, color="#4B3D36"),
)


def base_plotly_layout(fig: go.Figure, height: int = 385, title: str = "") -> go.Figure:
    """Chuẩn hóa bố cục Plotly sạch, thoáng, chống đè chữ và cắt nhãn trục."""
    layout_kwargs: Dict[str, Any] = dict(
        height=height,
        margin=dict(l=55, r=35, t=88 if title else 44, b=45),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="-apple-system, BlinkMacSystemFont, Segoe UI, Arial, sans-serif", size=12, color="#2B1E18"),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#E5DDD5", font_size=12, font_color="#2B1E18"),
    )
    if title:
        layout_kwargs["title"] = dict(
            text=title,
            font=dict(size=14, color=WARM_PALETTE["brown"]),
            x=0.0,
            xanchor="left",
            y=0.97,
            yref="container",
            yanchor="top",
        )
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(automargin=True, gridcolor="#F2ECE6", zerolinecolor="#D8CEC4")
    fig.update_yaxes(automargin=True, gridcolor="#F2ECE6", zerolinecolor="#D8CEC4")
    return fig


def render_chart_card_header(title: str, subtitle: str, pill_text: str = "", pill_tone: str = "red") -> None:
    pill_html = f'<span class="chart-pill {pill_tone}">{pill_text}</span>' if pill_text else ""
    st.markdown(
        f"""
        <div class="chart-card-head">
            <div>
                <div class="chart-card-title">{title}</div>
                <div class="chart-card-sub">{subtitle}</div>
            </div>
            {pill_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_apple_kpi_card(
    label: str,
    icon: str,
    icon_tone: str,
    value: str,
    value_tone: str,
    pill_text: str,
    pill_tone: str,
    subtitle: str,
) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div>
                <div class="kpi-top">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-icon {icon_tone}">{icon}</div>
                </div>
                <div class="kpi-value {value_tone}">{value}</div>
                <div class="kpi-pill {pill_tone}">{pill_text}</div>
            </div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _polish_hyp_display(text: str) -> str:
    """Chuẩn hóa câu chữ hiển thị bảng Nhận định H1-H6 tại lớp giao diện (không sửa data_loader.py)."""
    repls = [
        ("Seeding bơm 5★ cho 6 CH", "đánh giá bất thường 5★ tại 6 cửa hàng"),
        ("dìm 1★ vào HL084", "đánh giá bất thường 1★ nhắm vào cửa hàng HL084"),
        ("viết spam dìm điểm", "tạo đánh giá bất thường hạ điểm"),
        ("Chỉ 321 spam", "Chỉ 321 đánh giá bất thường"),
        ("DiD bán kính ≤500m (20 CH", "DiD (so sánh chênh lệch trước - sau với nhóm đối chứng) bán kính ≤500m (20 cửa hàng"),
        ("ngoài cụm RM07", "ngoài RM07 (cụm quản lý vùng 07)"),
        ("Mở thêm CH gần CH cũ", "Mở thêm cửa hàng mới gần cửa hàng hiện hữu"),
        ("CH trong TTTM", "Cửa hàng trong TTTM"),
        ("CH Văn phòng", "cửa hàng Văn phòng"),
        ("chê giá", "phàn nàn về giá"),
        ("chê đồ uống", "phàn nàn đồ uống"),
        ("chê tốc độ", "phàn nàn tốc độ"),
        ("chê NV", "phàn nàn thái độ NV"),
        ("xóa sổ nỗi đau Gửi xe", "giải quyết điểm nghẽn Gửi xe"),
        ("đánh sập đúng", "giảm sâu rõ rệt tại"),
    ]
    out = str(text)
    for old, new in repls:
        out = out.replace(old, new)
    return out.replace("\u2014", "-").replace("\u2013", "-")


def build_minto_3_cards(kpis: Dict[str, Any], df_pareto: pd.DataFrame, full_default: bool, scope_label: str) -> List[tuple]:
    """Sinh 3 thẻ con Minto (Kết luận trước) cập nhật linh hoạt theo phạm vi đang lọc."""
    gap_s = fmt_num(kpis["gap_vs_comp"], 3, signed=True) + "★" if kpis["gap_vs_comp"] is not None else "N/A"
    top_asp = df_pareto.iloc[0]["Tên ngắn"] if len(df_pareto) > 0 else "Giá & Giá trị"
    top_asp_cnt = fmt_int(df_pareto.iloc[0]["Lượt chê"]) if len(df_pareto) > 0 else "0"

    if full_default:
        c1_body = (
            f"Điểm toàn chuỗi chênh <b>{gap_s}</b> so với đối thủ, nhưng <b>151 cửa hàng nền</b> giữ ổn định ~4,10★ suốt 24 tháng. "
            f"Sụt giảm H2/2025 tập trung tại <b>{kpis['rm07_deteriorating_count']}/{kpis['rm07_total_in_scope']} cửa hàng thuộc RM07 (cụm quản lý vùng 07, TP.HCM)</b> "
            "(giảm −0,67★ đến −1,23★ sau biến động nhân sự tháng 05/2025)."
        )
        c2_body = (
            f"Sau tăng giá 01/03/2025, nhóm cửa hàng hoạt động đủ 2 năm ghi nhận AOV (giá trị đơn hàng trung bình) <b>+{fmt_num(kpis['sss_aov_yoy_pct'])}%</b>, "
            f"lượng đơn <b>+{fmt_num(kpis['sss_orders_yoy_pct'])}%</b> và PVM (phân rã biến động giá, sản lượng và cơ cấu) <b>+{fmt_num(kpis['pvm_gross_rev_pct'])}%</b>. "
            f"Tuy nhiên <b>79,55%</b> phàn nàn giá đi kèm lỗi vận hành, dẫn đầu là thời gian chờ sáng P90 (mốc thời gian chờ của 90% đơn hàng) <b>{fmt_num(kpis['hn_office_peak_p90'])} phút</b> tại cửa hàng Văn phòng Hà Nội."
        )
        c3_body = (
            "(1) Thanh tra nhân sự & vận hành Top 3 cửa hàng thuộc cụm RM07 (<b>HL017, HL022, HL048</b>); "
            "(2) Mở quầy nhanh khung 07-10h tại nhóm Văn phòng để đưa P90 xuống dưới <b>8 phút</b>; "
            "(3) Siết khoảng cách mở mới <b>&gt; 500m</b> theo kiểm định DiD (so sánh chênh lệch trước - sau với nhóm đối chứng: −8,09% do chồng lấn điểm bán) và xử lý <b>32</b> đánh giá bất thường 1★ tại cửa hàng <b>HL084</b>."
        )
    else:
        peak_s = f"{fmt_num(kpis['filtered_peak_p90'])} phút" if kpis["filtered_peak_p90"] is not None else "N/A"
        c1_body = (
            f"Phạm vi đang lọc <b>{scope_label}</b> đạt <b>{fmt_num(kpis['hl_bayes_stars'], 3)}★</b> "
            f"(chênh đối thủ <b>{gap_s}</b>), có <b>{kpis['deteriorating_count']}/{kpis['n_stores']} cửa hàng</b> báo động đỏ "
            f"và <b>{fmt_num(kpis['neg_ai_pct'])}%</b> đánh giá tiêu cực AI."
        )
        c2_body = (
            f"Khía cạnh bị phàn nàn số 1 trong phạm vi lọc là <b>{top_asp}</b> ({top_asp_cnt} lượt phàn nàn). "
            f"Thời gian chờ P90 (mốc thời gian chờ của 90% đơn hàng) giờ cao điểm sáng đạt <b>{peak_s}</b> so với ngưỡng hài lòng <b>8,00 phút</b>; "
            f"toàn chuỗi hậu tăng giá 01/03 vẫn tăng sản lượng <b>+{fmt_num(kpis['sss_orders_yoy_pct'])}%</b>."
        )
        c3_body = (
            "Chuyển sang <b>Trang 2 - Chiến thuật</b> để xem ma trận phàn nàn theo loại hình & chỉ số giá, "
            "hoặc <b>Trang 3 - Vận hành</b> để lấy ngay danh sách Top 3 cửa hàng ưu tiên gọi điện tuần này."
        )

    return [
        ("1. Nghịch lý cục bộ tại RM07 (cụm quản lý vùng 07):", c1_body),
        ("2. Tăng giá thành công nhưng lộ điểm nghẽn chờ:", c2_body),
        ("3. 3 ưu tiên hành động ngay trong tuần:", c3_body),
    ]


# =============================================================================
# LUỒNG CHÍNH ỨNG DỤNG DASHBOARD 3 CẤP ĐỘ + TRỢ LÝ ẢO
# =============================================================================
def main() -> None:
    data = load_all_data()
    defaults = get_filter_defaults(data)

    city_options = [CITY_ALL_OPT] + defaults["cities"]
    type_options = [TYPE_ALL_OPT] + defaults["store_types"]
    rm_options = [RM_ALL_OPT] + defaults["region_managers"]
    src_options = [SRC_ALL_OPT] + defaults["sources"]

    # Khởi tạo session_state mặc định 1 dòng cho các bộ lọc Selectbox & 2 công tắc
    for key, val in [
        ("f_city", CITY_ALL_OPT),
        ("f_type", TYPE_ALL_OPT),
        ("f_rm", RM_ALL_OPT),
        ("f_source", SRC_ALL_OPT),
        ("f_period", defaults["time_period"]),
        ("f_exclude_spam", True),
        ("f_reliable_only", True),
    ]:
        if key not in st.session_state:
            st.session_state[key] = val

    # Tính trước số quán theo trạng thái bộ lọc hiện tại để hiển thị nhãn pill ở đầu Sidebar
    cur_cities = defaults["cities"] if st.session_state["f_city"].startswith("Tất cả") else [st.session_state["f_city"]]
    cur_types = defaults["store_types"] if st.session_state["f_type"].startswith("Tất cả") else [st.session_state["f_type"]]
    cur_rms = defaults["region_managers"] if st.session_state["f_rm"].startswith("Tất cả") else [st.session_state["f_rm"]]
    sc_preview = data["scorecard"]
    n_preview = int(
        (
            sc_preview["city"].isin(cur_cities)
            & sc_preview["store_type"].isin(cur_types)
            & sc_preview["region_manager"].isin(cur_rms)
        ).sum()
    )
    sb_pill_text = (
        "Toàn chuỗi"
        if (
            st.session_state["f_city"].startswith("Tất cả")
            and st.session_state["f_type"].startswith("Tất cả")
            and st.session_state["f_rm"].startswith("Tất cả")
            and st.session_state["f_source"].startswith("Tất cả")
            and st.session_state["f_period"] == TIME_PERIOD_OPTIONS[0]
        )
        else f"{n_preview} cửa hàng"
    )

    # =========================================================================
    # SIDEBAR TRÁI - GỌN TRONG 1 MÀN HÌNH (SELECTBOX 1 DÒNG + 2 THẺ CÔNG TẮC)
    # =========================================================================
    with st.sidebar:
        coffee_svg = (
            '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" '
            'stroke="#FFFFFF" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">'
            '<path d="M17 8h1a4 4 0 0 1 0 8h-1"/>'
            '<path d="M3 8h14v9a4 4 0 0 1-4 4H7a4 4 0 0 1-4-4Z"/>'
            '<line x1="6" y1="2" x2="6" y2="4"/><line x1="10" y1="2" x2="10" y2="4"/>'
            '<line x1="14" y1="2" x2="14" y2="4"/></svg>'
        )
        st.markdown(
            f"""
            <div class="sb-brand">
                <div class="sb-logo-box">{coffee_svg}</div>
                <div>
                    <div class="sb-brand-title">Highlands Coffee CX</div>
                    <div class="sb-brand-sub">Nhóm 5 - Lớp QTKD 2</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("↺ Đặt lại bộ lọc mặc định", key="btn_reset_filters", width="stretch"):
            st.session_state["f_city"] = CITY_ALL_OPT
            st.session_state["f_type"] = TYPE_ALL_OPT
            st.session_state["f_rm"] = RM_ALL_OPT
            st.session_state["f_source"] = SRC_ALL_OPT
            st.session_state["f_period"] = defaults["time_period"]
            st.session_state["f_exclude_spam"] = True
            st.session_state["f_reliable_only"] = True
            st.rerun()

        st.markdown(
            f"""
            <div class="sb-sec-head">
                <span class="sb-sec-title">BỘ LỌC DỮ LIỆU</span>
                <span class="sb-scope-pill">{sb_pill_text}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        sel_city_opt = st.selectbox(
            "Thành phố",
            options=city_options,
            key="f_city",
            format_func=lambda x: "Tất cả (5 Thành phố · 160 cửa hàng)" if x == CITY_ALL_OPT else x,
        )
        sel_type_opt = st.selectbox("Loại hình cửa hàng", options=type_options, key="f_type")
        sel_rm_opt = st.selectbox(
            "Quản lý vùng (mã RM01-RM10)",
            options=rm_options,
            key="f_rm",
            format_func=lambda x: "Tất cả (mã quản lý vùng RM01 - RM10)" if x == RM_ALL_OPT else x,
        )
        col_src, col_per = st.columns(2)
        with col_src:
            sel_src_opt = st.selectbox("Kênh đánh giá", options=src_options, key="f_source")
        with col_per:
            sel_period = st.selectbox("Thời gian", options=TIME_PERIOD_OPTIONS, key="f_period", format_func=lambda x: x.replace("\u2013", "-").replace("\u2014", "-"))

        st.markdown(
            '<div class="sb-sec-head"><span class="sb-sec-title">KIỂM SOÁT CHẤT LƯỢNG</span></div>',
            unsafe_allow_html=True,
        )

        with st.container(border=True, key="sb_card_spam"):
            c_txt1, c_tgl1 = st.columns([0.74, 0.26], vertical_alignment="center")
            with c_txt1:
                st.markdown(
                    '<div class="sb-tgl-title">Loại 321 đánh giá bất thường (Q7)</div>'
                    '<div class="sb-tgl-sub">289 bất thường 5★ &amp; 32 bất thường 1★</div>',
                    unsafe_allow_html=True,
                )
            with c_tgl1:
                exclude_spam = st.toggle(
                    "Loại 321 đánh giá bất thường (Q7)",
                    key="f_exclude_spam",
                    label_visibility="collapsed",
                    help="Mặc định BẬT. Loại 289 đánh giá bất thường 5★ (6 cửa hàng) và 32 đánh giá bất thường 1★ (cửa hàng HL084). Tắt để tự kiểm tra độ nhạy trực tiếp.",
                )

        with st.container(border=True, key="sb_card_reliable"):
            c_txt2, c_tgl2 = st.columns([0.74, 0.26], vertical_alignment="center")
            with c_txt2:
                st.markdown(
                    '<div class="sb-tgl-title">Chỉ dùng tháng tin cậy</div>'
                    '<div class="sb-tgl-sub">Loại 20.310 dòng mốc năm ước lượng</div>',
                    unsafe_allow_html=True,
                )
            with c_tgl2:
                reliable_only = st.toggle(
                    "Chỉ dùng tháng tin cậy",
                    key="f_reliable_only",
                    label_visibility="collapsed",
                    help="Mặc định BẬT cho chuỗi thời gian. Loại 20.310 dòng mốc năm ước lượng (approx_year) trên Google Maps để tránh đỉnh nhiễu giả tháng 2025-01.",
                )

        st.markdown(
            """
            <div class="trust-pill">
                <div class="trust-pill-title">✅ Độ tin cậy Dữ liệu &amp; AI</div>
                <b>• Dữ liệu sạch (BG3):</b> 8/8 đối soát = 0 lệch.<br>
                <b>• Mẫu 5% đơn hàng:</b> Chỉ báo %, AOV (giá trị đơn TB) &amp; PVM (giá-sản lượng-cơ cấu).<br>
                <b>• AI (BG4):</b> Kappa <b>0,965</b> · Macro-F1 <b>0,958</b> · Hậu kiểm <b>98%</b>.<br>
                <b>• Lọc đánh giá bất thường (Q7):</b> 321 dòng · Kiểm định tay <b>50/50</b>.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Ánh xạ 4 bộ lọc Selectbox về danh sách đầy đủ cho apply_filters(...)
    sel_cities = defaults["cities"] if sel_city_opt.startswith("Tất cả") else [sel_city_opt]
    sel_types = defaults["store_types"] if sel_type_opt.startswith("Tất cả") else [sel_type_opt]
    sel_rms = defaults["region_managers"] if sel_rm_opt.startswith("Tất cả") else [sel_rm_opt]
    sel_sources = defaults["sources"] if sel_src_opt.startswith("Tất cả") else [sel_src_opt]

    # Tính toán dữ liệu đồng bộ 100% từ app/data_loader.py
    full_default = is_full_default_scope(data, sel_cities, sel_types, sel_rms, sel_sources, sel_period)
    sc_f, panel_f, rev_f = apply_filters(
        data, sel_cities, sel_types, sel_rms, sel_sources, sel_period, exclude_spam=exclude_spam
    )
    if len(sc_f) == 0:
        st.warning("Không có cửa hàng nào thỏa tổ hợp bộ lọc hiện tại. Vui lòng chọn lại hoặc bấm **Đặt lại bộ lọc mặc định** ở thanh bên trái.")
        st.stop()

    sc_dyn = compute_dynamic_bayesian(rev_f, sc_f, exclude_spam=exclude_spam, full_default=full_default, data=data)
    kpis = compute_strategic_kpis(data, sc_dyn, panel_f, rev_f, exclude_spam=exclude_spam, full_default=full_default)
    df_pareto = compute_aspect_pareto(rev_f, data)

    scope_label = "Toàn chuỗi 160 cửa hàng" if full_default else f"{len(sc_dyn)} cửa hàng đang lọc · {sel_period}"
    pill_spam = "🛡️ Đã lọc 321 đánh giá bất thường" if exclude_spam else "⚠️ Đang gồm 321 đánh giá bất thường"
    pill_rel = "📅 Tháng tin cậy: BẬT" if reliable_only else "📅 Tháng tin cậy: TẮT"

    # =========================================================================
    # HERO BANNER 2 CỘT TRÁI / PHẢI
    # =========================================================================
    st.markdown(
        f"""
        <div class="hl-banner">
            <div class="hl-banner-left">
                <div class="hl-banner-eyebrow">HỒ SƠ HLC-CX-DA-01 · DỮ LIỆU 01/2024 - 12/2025</div>
                <h1>HIGHLANDS COFFEE - BẢNG ĐIỀU KHIỂN TRẢI NGHIỆM KHÁCH HÀNG</h1>
                <div class="hl-banner-sub">Hệ thống Quản trị 3 Cấp độ &amp; Trợ lý Ảo Hỏi Đáp Chống Sai Lệch Số Liệu (160 cửa hàng)</div>
            </div>
            <div class="hl-banner-pills">
                <span class="hl-glass-pill">📍 {len(sc_dyn)} cửa hàng · {fmt_int(kpis['n_reviews_total'])} đánh giá</span>
                <span class="hl-glass-pill">{pill_spam}</span>
                <span class="hl-glass-pill">{pill_rel}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Trang 1 - Chiến lược",
        "🎯 Trang 2 - Chiến thuật",
        "🛠️ Trang 3 - Vận hành",
        "🤖 Trang 4 - Trợ lý Ảo",
    ])

    # =========================================================================
    # TRANG 1 - CHIẾN LƯỢC (BAN GIÁM ĐỐC)
    # =========================================================================
    with tab1:
        # 5 Thẻ KPI chuẩn Apple (không vạch dọc trái)
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            star_txt = f"{fmt_num(kpis['hl_bayes_stars'], 3)}★" if kpis["hl_bayes_stars"] is not None else "N/A"
            gap_txt = f"Chênh {fmt_num(kpis['gap_vs_comp'], 3, signed=True)}★" if kpis["gap_vs_comp"] is not None else "Không có đối thủ gần"
            gap_tone = "pink" if (kpis["gap_vs_comp"] or 0) < 0 else "green"
            sub1 = (
                f"{fmt_num(kpis['pct_below_comp'], 1)}% cửa hàng thấp hơn đối thủ"
                if kpis["pct_below_comp"] is not None
                else "Không có đối thủ ghép cặp"
            )
            render_apple_kpi_card(
                label="Điểm sao vs Đối thủ",
                icon="⭐",
                icon_tone="amber",
                value=star_txt,
                value_tone="brown",
                pill_text=gap_txt,
                pill_tone=gap_tone,
                subtitle=sub1,
            )

        with c2:
            render_apple_kpi_card(
                label="Tỷ lệ Tiêu cực AI",
                icon="💬",
                icon_tone="amber",
                value=f"{fmt_num(kpis['neg_ai_pct'], 2)}%",
                value_tone="brown",
                pill_text=f"{fmt_int(kpis['neg_ai_cnt'])} đánh giá",
                pill_tone="amber",
                subtitle=f"Kèm {fmt_num(kpis['mix_ai_pct'], 2)}% đánh giá hỗn hợp",
            )

        with c3:
            if full_default:
                wait_main = f"{fmt_num(kpis['hn_office_peak_p90'], 2)} phút"
                wait_sub = "P90 (90% đơn) · Cửa hàng Văn phòng HN"
                wait_tone = "red"
                wait_pill_tone = "pink"
            else:
                w_val = kpis["filtered_peak_p90"]
                wait_main = f"{fmt_num(w_val, 2)} phút" if w_val is not None else "N/A"
                wait_tone = "red" if (w_val or 0) > 8.0 else "green"
                wait_pill_tone = "pink" if (w_val or 0) > 8.0 else "green"
                wait_sub = (
                    f"P90 cao nhất nhóm lọc: {fmt_num(kpis['max_peak_p90'], 2)} phút"
                    if kpis["max_peak_p90"] is not None
                    else "Phạm vi đang lọc"
                )
            render_apple_kpi_card(
                label="Chờ cao điểm sáng (P90)",
                icon="⏱️",
                icon_tone="rose",
                value=wait_main,
                value_tone=wait_tone,
                pill_text="Ngưỡng chuẩn 8 phút",
                pill_tone=wait_pill_tone,
                subtitle=wait_sub,
            )

        with c4:
            aov_pre_k = fmt_num(kpis["sss_aov_pre"] / 1000.0, 1)
            aov_post_k = fmt_num(kpis["sss_aov_post"] / 1000.0, 1)
            render_apple_kpi_card(
                label="Hậu tăng giá 01/03 (AOV)",
                icon="📈",
                icon_tone="green",
                value=f"+{fmt_num(kpis['sss_aov_yoy_pct'], 2)}%",
                value_tone="green",
                pill_text=f"Lượng đơn +{fmt_num(kpis['sss_orders_yoy_pct'], 2)}%",
                pill_tone="green",
                subtitle=f"Giá trị đơn TB: {aov_pre_k}k → {aov_post_k}k",
            )

        with c5:
            rm_tot = kpis["rm07_total_in_scope"]
            rm_det = kpis["rm07_deteriorating_count"]
            pill5 = f"{rm_det}/{rm_tot} cửa hàng ở RM07" if rm_tot > 0 else f"{kpis['deteriorating_count']} cửa hàng giảm ≥0,25★"
            sub5 = "RM07 (cụm quản lý vùng 07, TP.HCM)" if rm_tot > 0 else "Theo tiêu chí BG1 (H1→H2/2025)"
            render_apple_kpi_card(
                label="Cửa hàng Báo động đỏ",
                icon="🚨",
                icon_tone="rose",
                value=f"{kpis['deteriorating_count']} / {kpis['n_stores']} cửa hàng",
                value_tone="red",
                pill_text=pill5,
                pill_tone="pink" if kpis["deteriorating_count"] > 0 else "green",
                subtitle=sub5,
            )

        # Hộp Tóm tắt Điều hành Minto - Lưới 3 thẻ con ngang
        minto_cards = build_minto_3_cards(kpis, df_pareto, full_default, scope_label)
        cards_html = "".join(
            f'<div class="minto-subcard"><div class="minto-sub-head">{h}</div><div class="minto-sub-body">{b}</div></div>'
            for h, b in minto_cards
        )
        st.markdown(
            f"""
            <div class="minto-shell">
                <div class="minto-shell-title">📌 Tóm tắt Điều hành (Kết luận trước cho Ban Giám đốc)</div>
                <div class="minto-grid">{cards_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Hàng biểu đồ 1: Q1 Đối thủ (trái) & Q5 PVM sạch không đè chữ (phải)
        col_s1, col_s2 = st.columns([1.14, 1.06])
        with col_s1:
            with st.container(border=True, key="card_t1_q1"):
                df_city, df_brand = compute_city_brand_comparison(
                    data, sc_dyn, exclude_spam=exclude_spam, full_default=full_default
                )
                gap_pill = (
                    f"Chênh {fmt_num(kpis['gap_vs_comp'], 3, signed=True)}★"
                    if kpis["gap_vs_comp"] is not None
                    else "Q1"
                )
                render_chart_card_header(
                    "Q1 - Vị thế Điểm sao Highlands vs Đối thủ lân cận",
                    "So sánh ghép cặp theo 5 Thành phố hoặc 9 Thương hiệu (Phúc Long, KATINAT & chuỗi khác)",
                    pill_text=gap_pill,
                    pill_tone="red",
                )
                cmp_mode = st.radio(
                    "Góc nhìn so sánh đối thủ:",
                    ["Theo 5 Thành phố", "Theo Thương hiệu đối thủ (Phúc Long, KATINAT & khác)"],
                    horizontal=True,
                    label_visibility="collapsed",
                    key="t1_cmp_mode",
                )
                if cmp_mode == "Theo 5 Thành phố" and len(df_city) > 0:
                    fig_q1 = go.Figure()
                    fig_q1.add_trace(go.Bar(
                        name="Highlands (Bayesian★)",
                        x=df_city["Thành phố"],
                        y=df_city["Highlands (Bayes★)"],
                        marker_color=WARM_PALETTE["red"],
                        text=df_city["Highlands (Bayes★)"].map(lambda v: f"{fmt_num(v, 3)}★"),
                        textposition="outside",
                        cliponaxis=False,
                    ))
                    fig_q1.add_trace(go.Bar(
                        name="Đối thủ lân cận TB★",
                        x=df_city["Thành phố"],
                        y=df_city["Đối thủ TB★"],
                        marker_color=WARM_PALETTE["brown"],
                        text=df_city["Đối thủ TB★"].map(lambda v: f"{fmt_num(v, 3)}★"),
                        textposition="outside",
                        cliponaxis=False,
                    ))
                    fig_q1.update_layout(barmode="group", yaxis=dict(range=[3.75, 4.55], title="Điểm sao (1-5)"), legend=H_LEGEND)
                    base_plotly_layout(fig_q1, height=370)
                    st.plotly_chart(fig_q1, width="stretch")
                elif len(df_brand) > 0:
                    bar_cols = [
                        WARM_PALETTE["red"] if b in ("Phúc Long", "KATINAT") else WARM_PALETTE["taupe"]
                        for b in df_brand["Thương hiệu đối thủ"]
                    ]
                    fig_br = go.Figure()
                    fig_br.add_trace(go.Bar(
                        y=df_brand["Thương hiệu đối thủ"],
                        x=df_brand["Chênh lệch (Gap)"],
                        orientation="h",
                        marker_color=bar_cols,
                        text=[f"{fmt_num(g, 3, signed=True)}★ ({n} cửa hàng)" for g, n in zip(df_brand["Chênh lệch (Gap)"], df_brand["Số CH cạnh tranh"])],
                        textposition="outside",
                        cliponaxis=False,
                    ))
                    fig_br.add_vline(x=0, line_color=WARM_PALETTE["brown"], line_width=1.5)
                    fig_br.update_layout(xaxis=dict(range=[-0.50, 0.15], title="Chênh lệch Highlands − Đối thủ TB (sao)"))
                    base_plotly_layout(fig_br, height=370)
                    st.plotly_chart(fig_br, width="stretch")
                else:
                    st.info("Không có dữ liệu đối thủ ghép cặp trong phạm vi lọc hiện tại.")

        with col_s2:
            with st.container(border=True, key="card_t1_pvm"):
                render_chart_card_header(
                    "Q5 - Phân rã PVM (biến động giá, sản lượng và cơ cấu) theo điểm %",
                    "142 cửa hàng Same-Store · Sai số = 0 VNĐ · Không công bố VNĐ tuyệt đối (mẫu 5%)",
                    pill_text=f"+{fmt_num(kpis['pvm_gross_rev_pct'], 2)}% YoY",
                    pill_tone="green",
                )
                v_pp = float(kpis["pvm_vol_pp"])
                p_pp = float(kpis["pvm_price_pp"])
                m_pp = float(kpis["pvm_mix_pp"])
                tot_pp = float(kpis["pvm_gross_rev_pct"])

                pvm_x = [0, 1, 2, 3]
                pvm_labels = [
                    "Sản lượng<br>(+4,45% đơn)",
                    "Tăng giá<br>(Từ 01/03)",
                    "Cơ cấu<br>(Mix)",
                    "Tổng %Δ Doanh số<br>(Same-Store YoY)",
                ]
                # Tính tọa độ Waterfall tường minh để mọi cột khớp chính xác từng thành phần
                step1_top = v_pp
                step2_top = v_pp + p_pp
                mix_low = min(step2_top, step2_top + m_pp)
                mix_high = max(step2_top, step2_top + m_pp)

                bar_bases = [0.0, step1_top, mix_low, 0.0]
                bar_heights = [v_pp, p_pp, abs(m_pp), tot_pp]
                bar_colors = [
                    WARM_PALETTE["green"],
                    WARM_PALETTE["red"],
                    WARM_PALETTE["taupe"],
                    WARM_PALETTE["brown"],
                ]
                bar_line_widths = [0, 0, 3.5, 0]
                pvm_texts = [
                    f"+{fmt_num(v_pp, 2)} đ%",
                    f"+{fmt_num(p_pp, 2)} đ%",
                    f"{fmt_num(m_pp, 2, signed=True)} đ%",
                    f"+{fmt_num(tot_pp, 2)}%",
                ]
                pvm_hover = [
                    f"<b>Sản lượng (Volume)</b><br>Đóng góp: <b>+{fmt_num(v_pp, 2)} đ%</b> (40,5% tăng trưởng)<br>Từ 0,00% → {fmt_num(step1_top, 2)}%",
                    f"<b>Tăng giá (Price - 01/03/2025)</b><br>Đóng góp: <b>+{fmt_num(p_pp, 2)} đ%</b> (59,8% tăng trưởng)<br>Từ {fmt_num(step1_top, 2)}% → {fmt_num(step2_top, 2)}%",
                    f"<b>Cơ cấu (Mix - Nhóm món & cỡ)</b><br>Đóng góp: <b>{fmt_num(m_pp, 2, signed=True)} đ%</b> (−0,3% tăng trưởng)<br>Từ {fmt_num(step2_top, 2)}% → {fmt_num(tot_pp, 2)}%",
                    f"<b>Tổng %Δ Doanh số gộp (Same-Store YoY)</b><br>Tổng cộng: <b>+{fmt_num(tot_pp, 2)}%</b> (Sai số PVM = 0,0 VNĐ)",
                ]

                fig_pvm = go.Figure()
                for idx_b in range(4):
                    fig_pvm.add_trace(go.Bar(
                        x=[pvm_x[idx_b]],
                        y=[bar_heights[idx_b]],
                        base=[bar_bases[idx_b]],
                        width=0.50,
                        marker=dict(
                            color=bar_colors[idx_b],
                            line=dict(color=bar_colors[idx_b], width=bar_line_widths[idx_b]),
                        ),
                        hovertemplate=pvm_hover[idx_b] + "<extra></extra>",
                        showlegend=False,
                    ))

                # 3 đường nối bậc thang mảnh dẫn mắt đúng thứ tự cộng dồn Waterfall
                for x0, x1, y_lvl in [
                    (0.25, 0.75, step1_top),
                    (1.25, 1.75, step2_top),
                    (2.25, 2.75, tot_pp),
                ]:
                    fig_pvm.add_shape(
                        type="line",
                        x0=x0, x1=x1, y0=y_lvl, y1=y_lvl,
                        line=dict(color="#A89C92", width=1.4, dash="dot"),
                    )

                # Nhãn số liệu có nền trắng mờ đặt thẳng phía trên đỉnh từng thành phần (không bị đường lưới cắt chữ)
                label_tops = [step1_top, step2_top, mix_high, tot_pp]
                for idx_b in range(4):
                    fig_pvm.add_annotation(
                        x=pvm_x[idx_b],
                        y=label_tops[idx_b] + 0.35,
                        text=f"<b>{pvm_texts[idx_b]}</b>",
                        showarrow=False,
                        font=dict(size=11.5, color=bar_colors[idx_b]),
                        bgcolor="rgba(255,255,255,0.92)",
                        borderpad=2,
                        yanchor="bottom",
                    )

                base_plotly_layout(fig_pvm, height=405)
                fig_pvm.update_layout(
                    barmode="overlay",
                    showlegend=False,
                    margin=dict(l=54, r=62, t=24, b=52),
                )
                fig_pvm.update_xaxes(
                    automargin=True,
                    range=[-0.55, 3.78],
                    tickmode="array",
                    tickvals=pvm_x,
                    ticktext=pvm_labels,
                    tickangle=0,
                    tickfont=dict(size=10.5, color="#3D2E27"),
                    showgrid=False,
                    zeroline=False,
                )
                fig_pvm.update_yaxes(
                    automargin=True,
                    range=[0, 14.5],
                    dtick=3,
                    title="Đóng góp vào %Δ Doanh số mẫu 5% (đ%)",
                    title_font=dict(size=11.2),
                    tickfont=dict(size=10.8),
                    gridcolor="#F2ECE6",
                    zeroline=True,
                    zerolinewidth=1.5,
                    zerolinecolor="#CFC6BE",
                )
                st.plotly_chart(fig_pvm, width="stretch", theme=None)

        # Hàng biểu đồ 2: Chuỗi thời gian 24 tháng tách 151 cửa hàng nền vs 9 cửa hàng cụm RM07
        with st.container(border=True, key="card_t1_ts"):
            render_chart_card_header(
                "Q4 & Q5 - Diễn biến 24 tháng: 151 cửa hàng nền ổn định ~4,10★ vs RM07 (cụm quản lý vùng 07) giảm sâu từ 06/2025",
                "Phản hồi trực tiếp theo công tắc Tháng tin cậy (loại 20.310 dòng mốc năm ước lượng) ở thanh bên trái",
                pill_text="Nghịch lý RM07",
                pill_tone="red",
            )
            df_ts = compute_monthly_rm07_series(rev_f, reliable_months_only=reliable_only)
            ts_metric = st.radio(
                "Chọn chỉ số chuỗi thời gian:",
                [
                    "Điểm sao TB & Tỷ lệ phàn nàn Giá (Tách 151 cửa hàng nền vs 9 cửa hàng RM07)",
                    "Tỷ lệ phàn nàn Đồ uống - Chứng minh Nghịch lý Simpson cụm RM07",
                ],
                horizontal=True,
                label_visibility="collapsed",
                key="t1_ts_metric",
            )
            if len(df_ts) > 0:
                if ts_metric.startswith("Điểm sao"):
                    fig_ts = make_subplots(specs=[[{"secondary_y": True}]])
                    if df_ts["stars_non_rm07"].notna().any():
                        fig_ts.add_trace(go.Scatter(
                            x=df_ts["month"], y=df_ts["stars_non_rm07"], mode="lines+markers",
                            name="Điểm sao - 151 cửa hàng nền (ngoài RM07)", line=dict(color=WARM_PALETTE["green"], width=2.8),
                        ), secondary_y=False)
                    if df_ts["stars_rm07"].notna().any():
                        fig_ts.add_trace(go.Scatter(
                            x=df_ts["month"], y=df_ts["stars_rm07"], mode="lines+markers",
                            name="Điểm sao - Cụm 9 cửa hàng RM07 (TP.HCM)", line=dict(color=WARM_PALETTE["red"], width=3.0),
                        ), secondary_y=False)
                    fig_ts.add_trace(go.Bar(
                        x=df_ts["month"], y=df_ts["price_neg_all"],
                        name="% Phàn nàn Giá & Giá trị (trục phải)", marker_color=WARM_PALETTE["gold"], opacity=0.38,
                    ), secondary_y=True)
                    if "2025-03" in df_ts["month"].values:
                        fig_ts.add_vline(x="2025-03", line_dash="dash", line_color=WARM_PALETTE["brown"], line_width=1.6)
                        fig_ts.add_annotation(
                            x="2025-03", y=4.44, text="Tăng giá 01/03/2025", showarrow=False,
                            xanchor="right", xshift=-6,
                            bgcolor="rgba(255,255,255,0.92)", borderpad=3,
                            font=dict(size=11, color=WARM_PALETTE["brown"]),
                        )
                    if "2025-06" in df_ts["month"].values:
                        fig_ts.add_vline(x="2025-06", line_dash="dot", line_color=WARM_PALETTE["red"], line_width=1.6)
                        fig_ts.add_annotation(
                            x="2025-06", y=3.32, text="RM07 giảm sâu (Lag 1 sau biến động nhân sự 05/25)", showarrow=False,
                            xanchor="left", xshift=4,
                            bgcolor="rgba(255,255,255,0.92)", borderpad=3,
                            font=dict(size=11, color=WARM_PALETTE["red"]),
                        )
                    fig_ts.update_yaxes(title_text="Điểm sao TB (sao)", range=[2.95, 4.55], secondary_y=False)
                    fig_ts.update_yaxes(title_text="% Đánh giá phàn nàn Giá (%)", range=[0, 22], secondary_y=True)
                    fig_ts.update_layout(legend=H_LEGEND)
                    base_plotly_layout(fig_ts, height=390)
                    st.plotly_chart(fig_ts, width="stretch")
                else:
                    fig_dr = go.Figure()
                    if df_ts["drink_neg_non_rm07"].notna().any():
                        fig_dr.add_trace(go.Scatter(
                            x=df_ts["month"], y=df_ts["drink_neg_non_rm07"], mode="lines+markers",
                            name="% Phàn nàn Đồ uống - 151 cửa hàng nền (ngoài RM07)", line=dict(color=WARM_PALETTE["green"], width=2.8),
                        ))
                    if df_ts["drink_neg_rm07"].notna().any():
                        fig_dr.add_trace(go.Scatter(
                            x=df_ts["month"], y=df_ts["drink_neg_rm07"], mode="lines+markers",
                            name="% Phàn nàn Đồ uống - Cụm 9 cửa hàng RM07 (TP.HCM)", line=dict(color=WARM_PALETTE["red"], width=3.0),
                        ))
                    fig_dr.add_trace(go.Scatter(
                        x=df_ts["month"], y=df_ts["drink_neg_all"], mode="lines",
                        name="% Phàn nàn Đồ uống - Trung bình gộp chuỗi", line=dict(color=WARM_PALETTE["gold"], width=2.0, dash="dash"),
                    ))
                    if "2025-03" in df_ts["month"].values:
                        fig_dr.add_vline(x="2025-03", line_dash="dash", line_color=WARM_PALETTE["brown"])
                    fig_dr.update_layout(yaxis=dict(title="% Đánh giá phàn nàn Đồ uống & Đồ ăn"), legend=H_LEGEND)
                    base_plotly_layout(fig_dr, height=380)
                    st.plotly_chart(fig_dr, width="stretch")

        # Bảng chốt trạng thái 6/6 Nhận định H1-H6
        with st.container(border=True, key="card_t1_hyp"):
            render_chart_card_header(
                "🧭 Bảng Chốt Trạng thái 6/6 Nhận định Nội bộ (Q3: H1 - H6)",
                "Kiểm định thống kê xác định trên Golden Dataset: phân tách rõ Quan sát, Kiểm định & Giới hạn nhân quả",
                pill_text="6/6 Đã kiểm định",
                pill_tone="brown",
            )
            df_h = pd.DataFrame(HYPOTHESES_SUMMARY_TABLE)[["Mã", "Lãnh đạo & Nhận định", "Kết luận", "Bằng chứng cốt lõi"]].copy()
            df_h["Lãnh đạo & Nhận định"] = df_h["Lãnh đạo & Nhận định"].map(_polish_hyp_display)
            df_h["Bằng chứng cốt lõi"] = df_h["Bằng chứng cốt lõi"].map(_polish_hyp_display)

            def _highlight_verdict(val: str) -> str:
                if "BÁC BỎ" in val:
                    return f"background-color: {BRAND_COLORS['red_soft']}; color: {BRAND_COLORS['red']}; font-weight: 700;"
                if "ỦNG HỘ MẠNH" in val:
                    return f"background-color: {BRAND_COLORS['green_soft']}; color: {BRAND_COLORS['green']}; font-weight: 700;"
                return f"background-color: {BRAND_COLORS['gold_soft']}; color: {BRAND_COLORS['brown']}; font-weight: 700;"

            st.dataframe(
                df_h.style.map(_highlight_verdict, subset=["Kết luận"]),
                width="stretch",
                hide_index=True,
            )

    # =========================================================================
    # TRANG 2 - CHIẾN THUẬT (QUẢN LÝ VÙNG / VẬN HÀNH & MARKETING)
    # =========================================================================
    with tab2:
        # Hàng 1: Pareto 9 khía cạnh + OLS Tác động sao
        c_t1, c_t2 = st.columns([1.15, 1.0])
        with c_t1:
            with st.container(border=True, key="card_t2_pareto"):
                tot_comp = int(df_pareto["Lượt chê"].sum())
                render_chart_card_header(
                    "Q2 - Pareto 9 Khía cạnh bị phàn nàn",
                    "Top 5 khía cạnh chiếm >80% tổng lượt phàn nàn; dẫn đầu là Giá & Giá trị và Tốc độ phục vụ",
                    pill_text=f"{fmt_int(tot_comp)} lượt",
                    pill_tone="red",
                )
                fig_par = make_subplots(specs=[[{"secondary_y": True}]])
                bar_cols_p = [
                    WARM_PALETTE["red"] if i < 2 else (
                        WARM_PALETTE["coral"] if i < 4 else (
                            WARM_PALETTE["gold"] if i == 4 else (
                                WARM_PALETTE["taupe"] if i < 7 else WARM_PALETTE["sand"]
                            )
                        )
                    )
                    for i in range(len(df_pareto))
                ]
                fig_par.add_trace(go.Bar(
                    x=df_pareto["Tên ngắn"],
                    y=df_pareto["Lượt chê"],
                    name="Số lượt phàn nàn (−1)",
                    marker_color=bar_cols_p,
                    text=[f"{fmt_int(v)}<br>({fmt_num(p, 1)}%)" for v, p in zip(df_pareto["Lượt chê"], df_pareto["Tỷ trọng Pareto (%)"])],
                    textposition="outside",
                    cliponaxis=False,
                ), secondary_y=False)
                fig_par.add_trace(go.Scatter(
                    x=df_pareto["Tên ngắn"],
                    y=df_pareto["Tích lũy Pareto (%)"],
                    name="Tích lũy Pareto (%)",
                    mode="lines+markers",
                    line=dict(color=WARM_PALETTE["brown"], width=2.4),
                ), secondary_y=True)
                fig_par.add_hline(y=80, line_dash="dot", line_color=WARM_PALETTE["red"], secondary_y=True)
                max_par_y = max(float(df_pareto["Lượt chê"].max()), 1.0)
                fig_par.update_yaxes(title_text="Số lượt phàn nàn", range=[0, max_par_y * 1.22], secondary_y=False)
                fig_par.update_yaxes(title_text="Tích lũy Pareto (%)", range=[0, 114], secondary_y=True)
                fig_par.update_layout(legend=H_LEGEND)
                base_plotly_layout(fig_par, height=385)
                st.plotly_chart(fig_par, width="stretch")

        with c_t2:
            with st.container(border=True, key="card_t2_ols"):
                render_chart_card_header(
                    "Q2 - Mức kéo giảm điểm sao theo OLS (hồi quy tuyến tính)",
                    "Hệ số β_neg của OLS (hồi quy tuyến tính đa biến: mức giảm sao/lượt phàn nàn, p < 0,0001) & tác động lên chuỗi",
                    pill_text="#1 Tốc độ",
                    pill_tone="red",
                )
                df_ols = df_pareto.sort_values("β_neg OLS (sao/lượt)", ascending=True)
                o_cols = [
                    WARM_PALETTE["red"] if abs(d) >= 0.04 else (
                        WARM_PALETTE["coral"] if abs(d) >= 0.025 else (
                            WARM_PALETTE["gold"] if abs(d) >= 0.015 else WARM_PALETTE["taupe"]
                        )
                    )
                    for d in df_ols["Kéo tụt sao chuỗi"]
                ]
                fig_ols = go.Figure(go.Bar(
                    y=df_ols["Tên ngắn"],
                    x=df_ols["β_neg OLS (sao/lượt)"],
                    orientation="h",
                    marker_color=o_cols,
                    text=[f"{fmt_num(b, 2)}★  (Tác động: {fmt_num(d, 3, signed=True)}★)" for b, d in zip(df_ols["β_neg OLS (sao/lượt)"], df_ols["Kéo tụt sao chuỗi"])],
                    textposition="outside",
                    cliponaxis=False,
                ))
                fig_ols.update_layout(
                    xaxis=dict(range=[-2.95, 0.12], title="Hệ số β_neg OLS (mức giảm sao/lượt phàn nàn)"),
                    yaxis=dict(autorange="reversed"),
                )
                base_plotly_layout(fig_ols, height=385)
                st.plotly_chart(fig_ols, width="stretch")

        # Hàng 2: Heatmap 5 Loại hình × 9 Khía cạnh
        df_hm = compute_storetype_aspect_heatmap(rev_f)
        if len(df_hm) > 0:
            with st.container(border=True, key="card_t2_hm"):
                render_chart_card_header(
                    "Q2 & H4 - Ma trận Tỷ lệ Phàn nàn (%) theo Loại hình × 9 Khía cạnh",
                    "Nhóm Văn phòng tắc nghẽn Tốc độ phục vụ >30%; nhóm Mặt phố gặp trở ngại Gửi xe & Vị trí (7,71%) trong khi TTTM gần 0%",
                    pill_text="Văn phòng >30%",
                    pill_tone="amber",
                )
                hm_cols = [ASPECT_SHORT_VI[a] for a in ASPECTS]
                z_mat = df_hm[hm_cols].values
                y_lbls = [f"{idx} (n={fmt_int(df_hm.loc[idx, 'n'])})" for idx in df_hm.index]
                fig_hm = go.Figure(data=go.Heatmap(
                    z=z_mat,
                    x=hm_cols,
                    y=y_lbls,
                    colorscale=[[0.0, "#FFF9F5"], [0.25, "#FCD5CE"], [0.6, "#D96666"], [1.0, WARM_PALETTE["red"]]],
                    text=np.vectorize(lambda v: f"{fmt_num(v, 2)}%")(z_mat),
                    texttemplate="%{text}",
                    textfont=dict(size=12),
                    colorbar=dict(title="% Phàn nàn"),
                    hovertemplate="Loại hình: %{y}<br>Khía cạnh: %{x}<br>Tỷ lệ phàn nàn: <b>%{z:.2f}%</b><extra></extra>",
                ))
                fig_hm.update_layout(yaxis=dict(autorange="reversed"))
                base_plotly_layout(fig_hm, height=310)
                st.plotly_chart(fig_hm, width="stretch")

        # Hàng 3: Q5 Chỉ số Giá vs Đối thủ + Tách "Giá đắt" vs "Không đáng tiền"
        c_q5a, c_q5b = st.columns([1.2, 1.0])
        with c_q5a:
            with st.container(border=True, key="card_t2_pi"):
                render_chart_card_header(
                    "Q5 - Chỉ số Giá Highlands vs Phúc Long (104,1) & KATINAT (105,0)",
                    "Quy chuẩn dung tích & cỡ M: Giá trị > 100 nghĩa là Highlands đang bán cao hơn đối thủ",
                    pill_text="Ngưỡng 100",
                    pill_tone="amber",
                )
                pi_data = data["res_05b"]["Q5_price_hike_comprehensive"]["external_price_index"]
                df_cat_pi = pd.DataFrame(pi_data["by_category"])
                df_cat_pi = df_cat_pi[df_cat_pi["category"] != "Bánh mì"].copy()
                summary_rows = pd.DataFrame([
                    {
                        "category": "TỔNG TB (23/22 SKU)",
                        "pl_pi_before": pi_data["phuc_long"]["unweighted_before"],
                        "pl_pi_after": pi_data["phuc_long"]["unweighted_after"],
                        "kt_pi_before": pi_data["katinat"]["unweighted_before"],
                        "kt_pi_after": pi_data["katinat"]["unweighted_after"],
                    },
                    {
                        "category": "TỔNG GIA QUYỀN Q",
                        "pl_pi_before": pi_data["phuc_long"]["weighted_before"],
                        "pl_pi_after": pi_data["phuc_long"]["weighted_after"],
                        "kt_pi_before": pi_data["katinat"]["weighted_before"],
                        "kt_pi_after": pi_data["katinat"]["weighted_after"],
                    },
                ])
                df_pi_plot = pd.concat(
                    [summary_rows, df_cat_pi[["category", "pl_pi_before", "pl_pi_after", "kt_pi_before", "kt_pi_after"]]],
                    ignore_index=True,
                )
                pi_timing = st.radio(
                    "Mốc thời điểm chỉ số giá:",
                    ["Sau tăng giá 01/03/2025 (Hiện tại)", "Trước tăng giá 01/03/2025"],
                    horizontal=True,
                    label_visibility="collapsed",
                    key="t2_pi_timing",
                )
                col_pl = "pl_pi_after" if pi_timing.startswith("Sau") else "pl_pi_before"
                col_kt = "kt_pi_after" if pi_timing.startswith("Sau") else "kt_pi_before"
                fig_pi = go.Figure()
                fig_pi.add_trace(go.Bar(
                    name="Vs Phúc Long (23 SKU)",
                    x=df_pi_plot["category"],
                    y=df_pi_plot[col_pl],
                    marker_color=WARM_PALETTE["red"],
                    text=df_pi_plot[col_pl].map(lambda v: fmt_num(v, 1) if pd.notna(v) else ""),
                    textposition="outside",
                    cliponaxis=False,
                ))
                fig_pi.add_trace(go.Bar(
                    name="Vs KATINAT (22 SKU)",
                    x=df_pi_plot["category"],
                    y=df_pi_plot[col_kt],
                    marker_color=WARM_PALETTE["gold"],
                    text=df_pi_plot[col_kt].map(lambda v: fmt_num(v, 1) if pd.notna(v) else ""),
                    textposition="outside",
                    cliponaxis=False,
                ))
                fig_pi.add_hline(
                    y=100,
                    line_dash="dash",
                    line_color=WARM_PALETTE["brown"],
                    annotation_text="100 = Ngang giá đối thủ",
                    annotation_position="top right",
                    annotation=dict(bgcolor="rgba(255,255,255,0.90)", borderpad=2, font=dict(size=11, color=WARM_PALETTE["brown"])),
                )
                fig_pi.update_layout(barmode="group", yaxis=dict(range=[65, 168], title="Chỉ số Giá (>100 = đắt hơn)"), legend=H_LEGEND)
                base_plotly_layout(fig_pi, height=370)
                st.plotly_chart(fig_pi, width="stretch")

        with c_q5b:
            with st.container(border=True, key="card_t2_sep"):
                sep = data["res_05b"]["Q5_price_hike_comprehensive"]["expensive_vs_poor_value_separation"]
                co = sep["co_occur_by_aspect"]
                hw = sep["post_hike_high_wait_q75_vs_low_wait_q25_stores"]
                render_chart_card_header(
                    "Q5 - Tách biệt 'Giá cao' và 'Chưa xứng đáng với giá tiền'",
                    f"Hậu tăng giá: Nhóm cửa hàng chờ lâu (Q75 P90) phàn nàn giá {fmt_num(hw['rate1_pct'], 2)}% vs nhóm cửa hàng phục vụ nhanh (Q25 P90) {fmt_num(hw['rate2_pct'], 2)}% (gấp 1,94×, p < 0,0001)",
                    pill_text="79,55% kèm lỗi",
                    pill_tone="red",
                )
                df_sep = pd.DataFrame([
                    {"Nhóm": "Đi kèm ≥1 lỗi vận hành (Chưa xứng giá tiền)", "Tỷ lệ (%)": sep["co_occur_with_ops_pct"], "Màu": WARM_PALETTE["red"]},
                    {"Nhóm": "↳ Kèm Tốc độ chậm", "Tỷ lệ (%)": co["toc_do_phuc_vu"]["pct_of_price_neg"], "Màu": WARM_PALETTE["coral"]},
                    {"Nhóm": "↳ Kèm Gửi xe & Vị trí", "Tỷ lệ (%)": co["gui_xe_vi_tri"]["pct_of_price_neg"], "Màu": WARM_PALETTE["gold"]},
                    {"Nhóm": "↳ Kèm Thái độ NV", "Tỷ lệ (%)": co["nhan_vien"]["pct_of_price_neg"], "Màu": WARM_PALETTE["taupe"]},
                    {"Nhóm": "Phàn nàn Giá đơn độc (không nêu lỗi khác)", "Tỷ lệ (%)": sep["standalone_price_pct"], "Màu": WARM_PALETTE["sand"]},
                ])
                fig_sep = go.Figure(go.Bar(
                    y=df_sep["Nhóm"],
                    x=df_sep["Tỷ lệ (%)"],
                    orientation="h",
                    marker_color=df_sep["Màu"],
                    text=df_sep["Tỷ lệ (%)"].map(lambda v: f"{fmt_num(v, 1)}%"),
                    textposition="outside",
                    cliponaxis=False,
                ))
                fig_sep.update_layout(xaxis=dict(range=[0, 96], title="% trong 6.982 lượt phàn nàn Giá"), yaxis=dict(autorange="reversed"))
                base_plotly_layout(fig_sep, height=398)
                st.plotly_chart(fig_sep, width="stretch")

        # Hàng 4: Quản lý vùng RM01-RM10 / TWFE Lag + DiD San sẻ đơn hàng
        c_rm, c_did = st.columns([1.05, 1.05])
        with c_rm:
            with st.container(border=True, key="card_t2_rm"):
                rm_view_state = st.session_state.get("t2_rm_view", "Hiệu suất 10 Quản lý vùng (mã RM01-RM10)")
                rm_pill = "RM07: -0,80★" if rm_view_state.startswith("Hiệu suất") else "Độ trễ 1-2 tháng"
                render_chart_card_header(
                    "Q3-H3 & Q4 - Nhân sự nghỉ việc & Hiệu suất 10 mã quản lý vùng (RM01-RM10)",
                    "Biến động điểm sao H1 → H2/2025 theo vùng và độ trễ nghỉ việc theo TWFE (hồi quy cố định 2 chiều cửa hàng & tháng)",
                    pill_text=rm_pill,
                    pill_tone="red",
                )
                rm_view = st.radio(
                    "Chế độ xem nhân sự & vùng:",
                    ["Hiệu suất 10 Quản lý vùng (mã RM01-RM10)", "Mô hình độ trễ TWFE (cố định 2 chiều) Lag 0-3 tháng (H3)"],
                    horizontal=True,
                    label_visibility="collapsed",
                    key="t2_rm_view",
                )
                if rm_view.startswith("Hiệu suất"):
                    df_rm = compute_region_manager_summary(sc_dyn)
                    if len(df_rm) > 0:
                        rm_cols = [WARM_PALETTE["red"] if rm == "RM07" else WARM_PALETTE["taupe"] for rm in df_rm["Quản lý vùng"]]
                        fig_rm = go.Figure(go.Bar(
                            x=df_rm["Quản lý vùng"],
                            y=df_rm["Biến động H1→H2/2025"],
                            marker_color=rm_cols,
                            text=[f"{fmt_num(v, 2, signed=True)}★<br>(NV {fmt_num(t, 1)}%)" for v, t in zip(df_rm["Biến động H1→H2/2025"], df_rm["Nghỉ việc TB (%)"])],
                            textposition="outside",
                            cliponaxis=False,
                            customdata=df_rm[["Thành phố chính", "Số CH", "CH xấu đi rõ rệt", "Bayesian★ (gia quyền)"]],
                            hovertemplate="<b>%{x}</b> (%{customdata[0]})<br>Số cửa hàng: %{customdata[1]} (Báo động: %{customdata[2]})<br>Biến động H1→H2: <b>%{y:+.3f}★</b><br>Bayesian★: %{customdata[3]:.3f}★<extra></extra>",
                        ))
                        fig_rm.add_hline(
                            y=-0.25,
                            line_dash="dash",
                            line_color=WARM_PALETTE["red"],
                            annotation_text="Ngưỡng báo động (−0,25★)",
                            annotation_position="top right",
                            annotation=dict(bgcolor="rgba(255,255,255,0.90)", borderpad=2),
                        )
                        fig_rm.update_layout(yaxis=dict(range=[-1.32, 0.25], title="Biến động điểm sao H1 → H2/2025"))
                        base_plotly_layout(fig_rm, height=370)
                        st.plotly_chart(fig_rm, width="stretch")
                else:
                    h3_lags = pd.DataFrame(data["res_05b"]["Q3_six_hypotheses"]["H3_staff_turnover_lag"]["twfe_aspect_lags_nospam"])
                    fig_h3 = make_subplots(specs=[[{"secondary_y": True}]])
                    fig_h3.add_trace(go.Bar(
                        x=[f"Lag {l}T" for l in h3_lags["lag"]],
                        y=h3_lags["nv_neg_pp_beta_turnover"],
                        name="Tăng % phàn nàn Thái độ NV (đ%, phải)",
                        marker_color=WARM_PALETTE["gold"],
                        opacity=0.85,
                        text=h3_lags["nv_neg_pp_beta_turnover"].map(lambda v: f"{fmt_num(v, 1, signed=True)}đ%"),
                        textposition="outside",
                        cliponaxis=False,
                    ), secondary_y=True)
                    fig_h3.add_trace(go.Scatter(
                        x=[f"Lag {l}T" for l in h3_lags["lag"]],
                        y=h3_lags["stars_beta_turnover"],
                        name="Tác động lên Điểm sao (β, trái)",
                        mode="lines+markers+text",
                        line=dict(color=WARM_PALETTE["red"], width=3.0),
                        text=h3_lags["stars_beta_turnover"].map(lambda v: f"{fmt_num(v, 3, signed=True)}★"),
                        textposition="top center",
                        cliponaxis=False,
                    ), secondary_y=False)
                    fig_h3.add_hline(y=0, line_dash="dash", line_color=WARM_PALETTE["brown"], secondary_y=False)
                    fig_h3.update_yaxes(title_text="β Nghỉ việc → Điểm sao", range=[-0.65, 0.50], secondary_y=False)
                    fig_h3.update_yaxes(title_text="β Nghỉ việc → % Phàn nàn NV (đ%)", range=[-10, 50], secondary_y=True)
                    fig_h3.update_layout(legend=H_LEGEND)
                    base_plotly_layout(fig_h3, height=370)
                    st.plotly_chart(fig_h3, width="stretch")

        with c_did:
            with st.container(border=True, key="card_t2_did"):
                render_chart_card_header(
                    "Q6 & H5 - San sẻ đơn hàng / chồng lấn điểm bán qua DiD (so sánh chênh lệch trước - sau với nhóm đối chứng, ≤ 500m)",
                    "Xu hướng song song hợp lệ (F = 1,12, p = 0,3525); mở cửa hàng mới ≤ 500m làm giảm −8,09% đơn cửa hàng hiện hữu (p = 0,0017)",
                    pill_text="-8,09%",
                    pill_tone="red",
                )
                did500 = data["res_03"]["Q6_location_did"]["did_500m"]
                ev_map = {int(r["rel_month"]): r for r in did500["event_study"]}
                t_list = list(range(-6, 7))
                pcts, err_hi, err_lo, cols_e = [], [], [], []
                for t in t_list:
                    if t == -1 or t not in ev_map:
                        pcts.append(0.0); err_hi.append(0.0); err_lo.append(0.0); cols_e.append(WARM_PALETTE["brown"])
                    else:
                        r = ev_map[t]
                        b, se = r["beta_log"], r["se"]
                        p_eff = (np.exp(b) - 1) * 100
                        hi = (np.exp(b + 1.96 * se) - 1) * 100
                        lo = (np.exp(b - 1.96 * se) - 1) * 100
                        pcts.append(p_eff); err_hi.append(hi - p_eff); err_lo.append(p_eff - lo)
                        cols_e.append(WARM_PALETTE["red"] if (t >= 0 and r["p_value"] < 0.05) else WARM_PALETTE["taupe"])
                fig_did = go.Figure()
                fig_did.add_vrect(x0=-6.5, x1=-0.5, fillcolor=BRAND_COLORS["green_soft"], opacity=0.42, line_width=0)
                fig_did.add_vrect(x0=-0.5, x1=6.5, fillcolor=BRAND_COLORS["red_soft"], opacity=0.42, line_width=0)
                fig_did.add_hline(y=0, line_color=WARM_PALETTE["brown"], line_width=1.2)
                fig_did.add_vline(x=-0.5, line_dash="dash", line_color=WARM_PALETTE["red"], line_width=1.6)
                fig_did.add_trace(go.Scatter(
                    x=t_list, y=pcts, mode="lines+markers",
                    line=dict(color=WARM_PALETTE["brown"], width=2.0),
                    marker=dict(color=cols_e, size=9),
                    error_y=dict(type="data", symmetric=False, array=err_hi, arrayminus=err_lo, color=WARM_PALETTE["red"]),
                    hovertemplate="Tháng t%{x:+d}: <b>%{y:+.2f}%</b><extra></extra>",
                    name="DiD %Δ Đơn hoàn thành",
                ))
                fig_did.update_layout(
                    xaxis=dict(tickmode="array", tickvals=t_list, ticktext=[f"t{t:+d}" if t != 0 else "t=0" for t in t_list], title="Tháng tương đối so với khai trương cửa hàng mới (≤500m)"),
                    yaxis=dict(range=[-20, 12], title="%Δ Đơn hoàn thành vs Đối chứng"),
                    showlegend=False,
                    annotations=[
                        dict(x=-3.5, y=9.5, text="Xu hướng song song hợp lệ<br>F=1,12 (p=0,3525)", showarrow=False, bgcolor="#FFFFFF", bordercolor=WARM_PALETTE["green"], font=dict(size=10.5, color=WARM_PALETTE["green"])),
                        dict(x=3.2, y=9.5, text="<b>DiD ≤500m: −8,09% (p=0,0017)</b><br>Độ nhạy ≤800m: −5,08% (p=0,0102)", showarrow=False, bgcolor="#FFFFFF", bordercolor=WARM_PALETTE["red"], font=dict(size=10.5, color=WARM_PALETTE["red"])),
                    ],
                )
                base_plotly_layout(fig_did, height=405)
                st.plotly_chart(fig_did, width="stretch")

    # =========================================================================
    # TRANG 3 - VẬN HÀNH (TOP 3 KHẨN CẤP CHUẨN APPLE + KHOAN SÂU CỬA HÀNG)
    # =========================================================================
    with tab3:
        st.markdown(
            """
            <div class="section-head-row">
                <div class="section-head-title">🚨 Top 3 Cửa hàng Cần gọi gấp tuần này</div>
                <span class="badge-fast-green">⚡ Tìm thấy dưới 2 phút</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        sc_prio = sc_dyn.sort_values("priority_score", ascending=False).reset_index(drop=True)
        top3 = sc_prio.head(3)
        cols_t3 = st.columns(min(3, len(top3)))
        for idx, (_, r) in enumerate(top3.iterrows()):
            pain_pairs = sorted([(ASPECT_SHORT_VI[a], float(r[f"neg_{a}_ns"])) for a in ASPECTS], key=lambda x: -x[1])[:2]
            pain_txt = f"Trọng tâm phàn nàn: {pain_pairs[0][0]} ({fmt_num(pain_pairs[0][1], 1)}%) · {pain_pairs[1][0]} ({fmt_num(pain_pairs[1][1], 1)}%)"
            d_h2 = f"Giảm {fmt_num(r['delta_h2_h1'], 3, signed=True)}★" if pd.notna(r["delta_h2_h1"]) else "Cửa hàng mới mở"
            pill_cls = "red" if idx < 2 else "amber"
            with cols_t3[idx]:
                st.markdown(
                    f"""
                    <div class="top3-card">
                        <div>
                            <div class="top3-row-head">
                                <span class="urgent-pill {pill_cls}">#{idx+1} Khẩn cấp</span>
                                <span class="top3-region">Quản lý vùng {r['region_manager']} · {r['city']}</span>
                            </div>
                            <div class="top3-name">{r['store_id']} - {r['store_name']}</div>
                            <div class="top3-stats">
                                Điểm sao: <b>{fmt_num(r['active_bayes_stars'], 3)}★</b> · <b>{d_h2}</b>
                            </div>
                        </div>
                        <div class="top3-pain">{pain_txt}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

        # Bảng Top 10/15 Can thiệp vs Top 10 Mẫu hình Học hỏi + CSV UTF-8
        col_rank1, col_rank2 = st.columns([1.35, 1.0])
        with col_rank1:
            with st.container(border=True, key="card_t3_prio"):
                render_chart_card_header(
                    "📋 Bảng Xếp hạng Can thiệp Tuần theo PS_i (chỉ số ưu tiên can thiệp cửa hàng)",
                    "Top 10 cửa hàng chiếm 18,55% tổng phản hồi 1-2★ toàn chuỗi - tải CSV giao việc trực tiếp cho quản lý vùng",
                    pill_text="Ưu tiên gọi điện",
                    pill_tone="red",
                )
                rank_mode = st.radio(
                    "Chế độ xếp hạng:",
                    ["Top 10 Ưu tiên Tuần (theo PS_i - Q8)", "Top 15 Ưu tiên (theo PS_i)", "Top 15 Điểm CX thấp nhất (/100 - Q4)"],
                    horizontal=True,
                    label_visibility="collapsed",
                    key="t3_rank_mode",
                )
                if rank_mode.startswith("Top 10"):
                    df_w = sc_prio.head(10).copy()
                elif rank_mode.startswith("Top 15 Ưu"):
                    df_w = sc_prio.head(15).copy()
                else:
                    df_w = sc_dyn.sort_values("cx_score_100", ascending=True).head(15).copy()

                def _top2_str(row) -> str:
                    ps = sorted([(ASPECT_SHORT_VI[a], float(row[f"neg_{a}_ns"])) for a in ASPECTS], key=lambda x: -x[1])[:2]
                    return f"{ps[0][0]} ({fmt_num(ps[0][1], 1)}%), {ps[1][0]} ({fmt_num(ps[1][1], 1)}%)"

                df_w["Top 2 phàn nàn"] = df_w.apply(_top2_str, axis=1)
                df_w_disp = pd.DataFrame({
                    "Hạng": range(1, len(df_w) + 1),
                    "Mã cửa hàng": df_w["store_id"].values,
                    "Tên cửa hàng": df_w["store_name"].values,
                    "Thành phố": df_w["city"].values,
                    "Loại hình": df_w["store_type"].values,
                    "Quản lý vùng": df_w["region_manager"].values,
                    "PS_i": df_w["priority_score"].round(3).values,
                    "CX (/100)": df_w["cx_score_100"].round(1).values,
                    "Bayes★": df_w["active_bayes_stars"].round(3).values,
                    "H1→H2": df_w["delta_h2_h1"].round(3).values,
                    "Chờ P90 (p)": df_w["wait_p90"].round(1).values,
                    "Nghỉ việc %": df_w["turnover_weighted_pct"].round(1).values,
                    "Top 2 khía cạnh phàn nàn": df_w["Top 2 phàn nàn"].values,
                })
                st.dataframe(df_w_disp, width="stretch", hide_index=True, height=375)
                st.download_button(
                    "📥 Tải CSV Giao việc Quản lý vùng (UTF-8)",
                    data=df_to_csv_bytes(df_w_disp),
                    file_name="highlands_top_priority_stores_action.csv",
                    mime="text/csv",
                    width="stretch",
                )

        with col_rank2:
            with st.container(border=True, key="card_t3_best"):
                render_chart_card_header(
                    "🌟 Top 10 Cửa hàng Mẫu hình Học hỏi",
                    "Nhóm cửa hàng đạt Điểm CX cao nhất để nhân rộng quy trình phục vụ chuẩn",
                    pill_text="Chuẩn mực CX",
                    pill_tone="green",
                )
                df_best = sc_dyn.sort_values("cx_score_100", ascending=False).head(10).copy()
                df_b_disp = pd.DataFrame({
                    "Hạng": range(1, len(df_best) + 1),
                    "Mã cửa hàng": df_best["store_id"].values,
                    "Tên cửa hàng": df_best["store_name"].values,
                    "Thành phố": df_best["city"].values,
                    "Loại hình": df_best["store_type"].values,
                    "CX (/100)": df_best["cx_score_100"].round(1).values,
                    "Bayes★": df_best["active_bayes_stars"].round(3).values,
                    "Chênh đối thủ": df_best["active_gap_vs_comp"].round(3).values,
                    "Chờ P90 (p)": df_best["wait_p90"].round(1).values,
                })
                st.dataframe(df_b_disp, width="stretch", hide_index=True, height=408)
                st.download_button(
                    "📥 Tải CSV Top 10 Mẫu hình Học hỏi (UTF-8)",
                    data=df_to_csv_bytes(df_b_disp),
                    file_name="highlands_top10_benchmark_stores.csv",
                    mime="text/csv",
                    width="stretch",
                )

        # KHU VỰC KHOAN SÂU 1 CỬA HÀNG (STORE DRILL-DOWN HL001-HL160)
        st.markdown(
            """
            <div class="section-head-row" style="margin-top:0.55rem;">
                <div class="section-head-title">🔍 Khoan sâu Hồ sơ 1 Cửa hàng (HL001 đến HL160)</div>
                <span class="chart-pill brown">Xếp sẵn theo độ khẩn cấp</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        store_options_df = sc_prio[["store_id", "store_name", "city", "store_type", "region_manager"]].copy()
        store_labels = [
            f"{r['store_id']} - {r['store_name']} ({r['city']} · {r['store_type']} · {r['region_manager']})"
            for _, r in store_options_df.iterrows()
        ]
        label_to_sid = dict(zip(store_labels, store_options_df["store_id"].tolist()))
        selected_store_lbl = st.selectbox(
            "Chọn cửa hàng cần chẩn đoán chi tiết:",
            options=store_labels,
            index=0,
            key="t3_store_select",
        )
        sid = label_to_sid[selected_store_lbl]
        dd = get_store_drilldown(data, sid, exclude_spam=exclude_spam, reliable_months_only=reliable_only)
        prof = dd["profile"]
        sp_info = dd["spam_info"]

        if sp_info is not None:
            is_attack = "1★" in str(sp_info.get("spam_type", ""))
            icon_sp = "🚨" if is_attack else "⚠️"
            sp_type_disp = (
                str(sp_info.get("spam_type", ""))
                .replace("Seeding bơm 5★", "Đánh giá bất thường 5★")
                .replace("Tấn công 1★", "Đánh giá bất thường 1★")
            )
            st.markdown(
                f"""
                <div class="spam-alert">
                    {icon_sp} <b>CỜ CẢNH BÁO ĐÁNH GIÁ BẤT THƯỜNG Q7 TẠI CỬA HÀNG {sid}:</b> Phát hiện <b>{sp_info['spam_cnt']} đánh giá bất thường</b>
                    (<code>{sp_type_disp}</code>, {sp_info['distinct_hashes']} tài khoản trên Google Maps).
                    Điểm Bayesian dịch chuyển từ <b>{fmt_num(sp_info.get('bayes_all', 0), 3)}★</b> (chưa lọc) →
                    <b>{fmt_num(sp_info.get('bayes_nospam', 0), 3)}★</b> (sau lọc sạch, <b>{fmt_num(sp_info.get('bayes_delta', 0), 3, signed=True)}★</b>;
                    thứ hạng #{sp_info.get('rank_all', '-')} → #{sp_info.get('rank_nospam', '-')}).
                </div>
                """,
                unsafe_allow_html=True,
            )

        # 6 Thẻ chỉ số nhanh của riêng cửa hàng
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        b_val = prof["bayesian_stars_nospam"] if exclude_spam else prof["bayesian_stars"]
        g_val = prof["rating_gap_vs_comp_nospam"] if exclude_spam else prof["rating_gap_vs_comp"]
        m1.metric("Bayesian★ (Đã lọc)" if exclude_spam else "Bayesian★ (Chưa lọc)", f"{fmt_num(b_val, 3)}★", f"{fmt_num(g_val, 3, signed=True)}★ vs đối thủ" if pd.notna(g_val) else "Không có đối thủ gần")
        m2.metric("Điểm CX (/100)", fmt_num(prof["cx_score_100"], 1), f"PS_i = {fmt_num(prof['priority_score'], 2, signed=True)}")
        m3.metric("Biến động H1→H2/25", f"{fmt_num(prof['delta_h2_h1'], 3, signed=True)}★" if pd.notna(prof["delta_h2_h1"]) else "Mới mở", "Báo động đỏ BG1" if prof["is_deteriorating_bg1"] else "Ổn định")
        m4.metric("Chờ sáng P90 (90% đơn)", f"{fmt_num(prof['morning_peak_wait_p90'], 1)}p" if pd.notna(prof["morning_peak_wait_p90"]) else "N/A", f"Toàn ngày P90: {fmt_num(prof['wait_p90'], 1)}p")
        m5.metric("Nghỉ việc TB/tháng", f"{fmt_num(prof['turnover_weighted_pct'], 1)}%", f"Thâm niên: {fmt_num(prof['avg_tenure_weighted'], 1)} tháng")
        m6.metric("Đánh giá hiển thị", fmt_int(dd["n_reviews_active"]), f"Tiêu cực AI: {fmt_num(prof['neg_ai_pct_ns'], 1)}%")

        st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)

        # Biểu đồ khoan sâu: 9 khía cạnh vs Chuỗi & Diễn biến 24 tháng của cửa hàng
        cd1, cd2 = st.columns([1.05, 1.15])
        with cd1:
            with st.container(border=True, key="card_t3_aspect"):
                render_chart_card_header(
                    f"Hồ sơ 9 Khía cạnh: Cửa hàng {sid} vs Trung bình chuỗi",
                    "Xác định nhanh khía cạnh phàn nàn vượt chuẩn chuỗi để họp giao ca",
                    pill_text=sid,
                    pill_tone="red",
                )
                df_ac = dd["aspect_comparison"]
                chart_kind = st.radio(
                    "Dạng biểu đồ 9 khía cạnh:",
                    ["Cột ngang so sánh", "Biểu đồ Radar"],
                    horizontal=True,
                    label_visibility="collapsed",
                    key="t3_chart_kind",
                )
                if chart_kind == "Cột ngang so sánh":
                    df_ac_s = df_ac.sort_values("Cửa hàng (%)", ascending=True)
                    fig_ac = go.Figure()
                    fig_ac.add_trace(go.Bar(
                        y=df_ac_s["Khía cạnh"], x=df_ac_s["Cửa hàng (%)"], orientation="h",
                        name=f"Cửa hàng {sid}", marker_color=WARM_PALETTE["red"],
                        text=df_ac_s["Cửa hàng (%)"].map(lambda v: f"{fmt_num(v, 1)}%"), textposition="outside",
                        cliponaxis=False,
                    ))
                    fig_ac.add_trace(go.Bar(
                        y=df_ac_s["Khía cạnh"], x=df_ac_s["TB Chuỗi (%)"], orientation="h",
                        name="TB toàn chuỗi", marker_color=WARM_PALETTE["sand"],
                    ))
                    max_ac_x = max(float(df_ac_s["Cửa hàng (%)"].max()), float(df_ac_s["TB Chuỗi (%)"].max()), 10.0)
                    fig_ac.update_layout(barmode="group", xaxis=dict(range=[0, max_ac_x * 1.18], title="% Đánh giá phàn nàn"), legend=H_LEGEND)
                    base_plotly_layout(fig_ac, height=360)
                    st.plotly_chart(fig_ac, width="stretch")
                else:
                    cats_r = df_ac["Khía cạnh"].tolist() + [df_ac["Khía cạnh"].iloc[0]]
                    st_r = df_ac["Cửa hàng (%)"].tolist() + [df_ac["Cửa hàng (%)"].iloc[0]]
                    ch_r = df_ac["TB Chuỗi (%)"].tolist() + [df_ac["TB Chuỗi (%)"].iloc[0]]
                    fig_rad = go.Figure()
                    fig_rad.add_trace(go.Scatterpolar(r=st_r, theta=cats_r, fill="toself", name=f"Cửa hàng {sid}", line_color=WARM_PALETTE["red"], fillcolor="rgba(178,40,48,0.22)"))
                    fig_rad.add_trace(go.Scatterpolar(r=ch_r, theta=cats_r, fill="toself", name="TB toàn chuỗi", line_color=WARM_PALETTE["brown"], fillcolor="rgba(83,56,44,0.10)"))
                    fig_rad.update_layout(polar=dict(radialaxis=dict(visible=True)), legend=H_LEGEND)
                    base_plotly_layout(fig_rad, height=365)
                    fig_rad.update_layout(margin=dict(t=56, b=40))
                    st.plotly_chart(fig_rad, width="stretch")

        with cd2:
            with st.container(border=True, key="card_t3_monthly"):
                render_chart_card_header(
                    f"Diễn biến 24 tháng của cửa hàng {sid}: Nghỉ việc vs Điểm sao",
                    "Đối chiếu chỉ báo dẫn dắt (tỷ lệ nghỉ việc %) với chỉ báo kết quả (điểm sao tháng)",
                    pill_text="24 tháng",
                    pill_tone="amber",
                )
                df_m = dd["monthly_series"]
                fig_m = make_subplots(specs=[[{"secondary_y": True}]])
                fig_m.add_trace(go.Bar(
                    x=df_m["month"], y=df_m["turnover_pct"],
                    name="Nghỉ việc % (Chỉ báo dẫn dắt, phải)", marker_color=WARM_PALETTE["gold"], opacity=0.48,
                ), secondary_y=True)
                fig_m.add_trace(go.Scatter(
                    x=df_m["month"], y=df_m["avg_stars"], mode="lines+markers",
                    name="Điểm sao tháng (Chỉ báo kết quả, trái)", line=dict(color=WARM_PALETTE["red"], width=2.8),
                ), secondary_y=False)
                if "2025-03" in df_m["month"].values:
                    fig_m.add_vline(x="2025-03", line_dash="dash", line_color=WARM_PALETTE["brown"])
                fig_m.update_yaxes(title_text="Điểm sao TB", range=[2.0, 5.05], secondary_y=False)
                fig_m.update_yaxes(title_text="Tỷ lệ nghỉ việc (%)", range=[0, max(28.0, float(df_m["turnover_pct"].max() or 20) + 5)], secondary_y=True)
                fig_m.update_layout(legend=H_LEGEND)
                base_plotly_layout(fig_m, height=392)
                st.plotly_chart(fig_m, width="stretch")

        # Bảng trích lọc đánh giá Tiêu cực / Hỗn hợp thực tế của cửa hàng
        with st.container(border=True, key="card_t3_reviews"):
            render_chart_card_header(
                f"💬 Đánh giá Tiêu cực & Hỗn hợp thực tế gần nhất tại cửa hàng {sid}",
                "Lọc theo khía cạnh hoặc từ khóa nguyên văn của khách hàng để đào tạo ca trực",
                pill_text="Nguyên văn khách",
                pill_tone="brown",
            )
            cf1, cf2, cf3 = st.columns([1.4, 1.0, 0.6])
            with cf1:
                asp_filter_labels = st.multiselect(
                    "Lọc theo khía cạnh bị phàn nàn:",
                    options=[ASPECT_SHORT_VI[a] for a in ASPECTS],
                    default=[],
                    key="t3_review_aspect_filter",
                    placeholder="Tất cả khía cạnh...",
                )
            with cf2:
                kw_search = st.text_input("Tìm từ khóa trong nội dung đánh giá:", value="", placeholder="VD: chờ lâu, nhạt, gửi xe, nhân viên...")
            with cf3:
                max_rows_rev = st.selectbox("Số dòng hiển thị:", [20, 50, 100], index=0)

            neg_df = dd["negative_mixed_reviews"].copy()
            if asp_filter_labels:
                short_to_col = {ASPECT_SHORT_VI[a]: a for a in ASPECTS}
                sel_cols = [short_to_col[lbl] for lbl in asp_filter_labels]
                mask_a = pd.Series(False, index=neg_df.index)
                for col in sel_cols:
                    mask_a = mask_a | (neg_df[col] == -1)
                neg_df = neg_df[mask_a]
            if kw_search.strip():
                neg_df = neg_df[neg_df["text_clean"].str.contains(kw_search.strip(), case=False, na=False)]

            def _list_neg_aspects(r) -> str:
                hits = [ASPECT_SHORT_VI[a] for a in ASPECTS if r[a] == -1]
                return ", ".join(hits) if hits else "(Phàn nàn chung)"

            if len(neg_df) > 0:
                neg_show = neg_df.head(max_rows_rev).copy()
                neg_show["Khía cạnh phàn nàn"] = neg_show.apply(_list_neg_aspects, axis=1)
                tbl_rev = pd.DataFrame({
                    "Mã đánh giá": neg_show["review_id"].values,
                    "Ngày ước lượng": neg_show["review_date_est"].astype(str).str.slice(0, 10).values,
                    "Kênh": neg_show["source"].values,
                    "Sao": neg_show["stars"].values,
                    "Cảm xúc AI": neg_show["sentiment"].values,
                    "Khía cạnh bị phàn nàn": neg_show["Khía cạnh phàn nàn"].values,
                    "Nội dung nguyên văn của khách hàng": neg_show["text_clean"].values,
                })
                st.caption(f"Tìm thấy **{fmt_int(len(neg_df))}** đánh giá Tiêu cực/Hỗn hợp khớp điều kiện (hiển thị {len(tbl_rev)} dòng mới nhất).")
                st.dataframe(tbl_rev, width="stretch", hide_index=True, height=340)
                st.download_button(
                    f"📥 Tải CSV Phản hồi khách hàng của cửa hàng {sid} để họp ca",
                    data=df_to_csv_bytes(tbl_rev),
                    file_name=f"highlands_{sid}_negative_reviews.csv",
                    mime="text/csv",
                )
            else:
                st.info("Không có đánh giá Tiêu cực/Hỗn hợp nào khớp bộ lọc tại cửa hàng này.")

    # =========================================================================
    # TRANG 4 - TRỢ LÝ ẢO AI AGENT CX (3 THẺ KIẾN TRÚC + 6 NÚT 3D + NÚT ĐỎ)
    # =========================================================================
    with tab4:
        st.markdown(
            f"""
            <div class="arch-shell">
                <div class="arch-shell-head">
                    <div class="arch-shell-title">🤖 Trợ lý Ảo Hỏi Đáp CX Highlands Coffee - Kiến trúc 3 Lớp Chống Sai Lệch Số Liệu</div>
                    <span class="chart-pill green">{AGENT_MODEL_ID} · temperature = 0 · 0% Sai lệch số liệu AI</span>
                </div>
                <div class="arch-grid">
                    <div class="arch-subcard">
                        <div class="arch-sub-title">1. Kho dữ liệu sạch cố định</div>
                        <div class="arch-sub-body">
                            Chỉ đọc Golden Dataset <code>data/clean/*.parquet</code> và bộ kết quả đã kiểm định <code>05b</code> (8/8 đối soát tổng = 0, tuyệt đối không sửa dữ liệu gốc).
                        </div>
                    </div>
                    <div class="arch-subcard">
                        <div class="arch-sub-title">2. Máy tính tự tính toán 100%</div>
                        <div class="arch-sub-body">
                            <b>11 công cụ Python/Pandas</b> chạy xác định ngoài LLM: mọi chỉ số sao, xếp hạng <code>PS_i</code> (ưu tiên can thiệp), <code>PVM</code> (giá-sản lượng-cơ cấu), <code>DiD</code> (so sánh trước - sau với đối chứng) và trích dẫn đánh giá đều tính bằng mã chuẩn.
                        </div>
                    </div>
                    <div class="arch-subcard">
                        <div class="arch-sub-title">3. Hàng rào kiểm định phạm vi dữ liệu</div>
                        <div class="arch-sub-body">
                            Tự động từ chối 5 nhóm ngoài phạm vi: doanh thu tuyệt đối mẫu 5%, chi phí/P&amp;L thiếu, BCTC KATINAT 2024-2025, kết luận nhân quả thiếu cơ sở &amp; mã cửa hàng/năm ngoài dữ liệu (<code>HL999</code>, <code>2026</code>).
                        </div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if "cx_chat_history" not in st.session_state:
            st.session_state["cx_chat_history"] = []
        if "cx_pending_prompt" not in st.session_state:
            st.session_state["cx_pending_prompt"] = ""

        # Khu vực 6 nút Demo 1-chạm (2 hàng × 3 nút kính 3D; nút #6 màu Đỏ Highlands nguyên khối)
        st.markdown(
            '<div style="font-size:0.84rem;font-weight:850;letter-spacing:0.45px;color:#53382C;margin:0.15rem 0 0.55rem 0;">'
            '⚡ 6 NÚT DEMO 1-CHẠM (BẤM THỬ ĐỂ KIỂM CHỨNG NGAY)</div>',
            unsafe_allow_html=True,
        )
        demo_ui_labels = [
            "🏆 Vị thế vs Đối thủ (Q1)",
            "🚨 Top 3 cửa hàng ưu tiên tuần này (Q8)",
            "📉 Giải mã RM07 - cụm quản lý vùng 07 (Q4)",
            "💰 Tăng giá 01/03 & phân rã PVM (Q5)",
            "🔍 Khoan sâu HL084 & đánh giá bất thường (Q7)",
            "🛡️ Kiểm định ngoài phạm vi: Tổng doanh thu thực tế 2025?",
        ]
        b_cols1 = st.columns(3)
        for i in range(3):
            if b_cols1[i].button(demo_ui_labels[i], key=f"demo_q_{i}", width="stretch"):
                st.session_state["cx_pending_prompt"] = SAMPLE_DEMO_QUESTIONS[i][1]
        b_cols2 = st.columns(3)
        for i in range(3, 6):
            if b_cols2[i - 3].button(demo_ui_labels[i], key=f"demo_q_{i}", width="stretch"):
                st.session_state["cx_pending_prompt"] = SAMPLE_DEMO_QUESTIONS[i][1]

        st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)

        # Form nhập câu hỏi tiếng Việt tự do + Nút Gửi màu Đỏ Highlands 3D
        with st.form(key="cx_agent_form", clear_on_submit=True):
            col_inp, col_btn = st.columns([4.6, 1.0], vertical_alignment="center")
            user_q = col_inp.text_input(
                "Đặt câu hỏi tiếng Việt cho Trợ lý Ảo CX:",
                value="",
                placeholder="VD: So sánh HL017 và HL132, kiểm tra chồng lấn điểm bán H5, hỏi tổng doanh thu thực tế 2025...",
                label_visibility="collapsed",
            )
            submitted = col_btn.form_submit_button("Gửi câu hỏi", width="stretch")

        col_ctrl1, col_ctrl2 = st.columns([3.6, 1.0])
        col_ctrl1.caption(
            f"Trạng thái lọc đánh giá bất thường đang đồng bộ với thanh bên trái: **{'Đã LOẠI 321 đánh giá bất thường Q7' if exclude_spam else 'Đang GỒM 321 đánh giá bất thường (chế độ độ nhạy)'}**."
        )
        if col_ctrl2.button("🗑️ Xóa lịch sử hội thoại", key="clear_cx_chat", width="stretch"):
            st.session_state["cx_chat_history"] = []
            st.session_state["cx_pending_prompt"] = ""
            st.rerun()

        active_q = ""
        if submitted and user_q.strip():
            active_q = user_q.strip()
        elif st.session_state.get("cx_pending_prompt"):
            active_q = st.session_state.pop("cx_pending_prompt")

        if active_q:
            with st.spinner("Đang kích hoạt Hàng rào kiểm định phạm vi, chạy Công cụ tính toán dữ liệu và tổng hợp câu trả lời..."):
                try:
                    if "cx_agent_instance" not in st.session_state:
                        st.session_state["cx_agent_instance"] = HighlandsCXAgent(data=data)
                    agent: HighlandsCXAgent = st.session_state["cx_agent_instance"]
                    res_agent = agent.ask(active_q, mode="v2_guardrailed", exclude_spam=exclude_spam)
                    st.session_state["cx_chat_history"].insert(0, res_agent)
                except Exception as err:
                    st.error(f"Không thể gọi Trợ lý Ảo CX: {err}. Vui lòng kiểm tra GEMINI_API_KEY trong tệp `.env`.")

        # Hiển thị lịch sử hỏi-đáp kèm khung minh bạch Tool Calls & JSON gốc
        if not st.session_state["cx_chat_history"]:
            st.info("👆 Hãy bấm một trong **6 nút Demo 1-chạm** ở trên (đặc biệt là nút Đỏ kiểm định câu hỏi ngoài phạm vi Mẫu 5%) hoặc gõ câu hỏi tiếng Việt bất kỳ.")
        else:
            for idx_h, item in enumerate(st.session_state["cx_chat_history"]):
                with st.container(border=True, key=f"chat_card_{idx_h}"):
                    st.markdown(f"**🧑 Câu hỏi #{len(st.session_state['cx_chat_history']) - idx_h}:** {item['question']}")
                    meta_badges = [
                        f"⏱️ `{item['latency_sec']:.2f}s`",
                        f"🧮 Công cụ chạy: `{len(item['tool_calls'])}`",
                        f"🪙 Tokens: `{fmt_int(item['total_tokens'])}`",
                    ]
                    if item["guardrails_triggered"]:
                        meta_badges.append(f"🛡️ Hàng rào kích hoạt: `{', '.join(item['guardrails_triggered'])}`")
                    st.caption(" &nbsp;|&nbsp; ".join(meta_badges))
                    st.markdown(item["answer_md"])
                    with st.expander("🔍 Minh bạch Công cụ tính toán & Dữ liệu JSON gốc (Kiểm chứng 0% sai lệch số liệu AI)", expanded=False):
                        if item["guardrails_triggered"]:
                            st.warning(f"Hàng rào đã kích hoạt: {', '.join(item['guardrails_triggered'])}")
                        if item["tool_calls"]:
                            for tc_i, tc in enumerate(item["tool_calls"], 1):
                                st.markdown(f"**Công cụ #{tc_i}:** `{tc['tool']}({tc['args']})` *(nguồn: {tc['source']})*")
                                st.json(tc["result"], expanded=False)
                        else:
                            st.write("Không cần gọi thêm công cụ dữ liệu (đã từ chối ngoài phạm vi ở lớp Hàng rào).")

    # Kích hoạt lớp JS nghiêng 3D & vệt sáng phản hồi chuột (bảo vệ 100% biểu đồ Plotly & DataFrame)
    inject_liquid_glass_3d_js()


if __name__ == "__main__":
    main()
