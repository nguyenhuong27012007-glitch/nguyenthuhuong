# -*- coding: utf-8 -*-
"""
Lớp Tải Dữ liệu & Tính toán Xác định (Deterministic Data Loader)
Dự án: Highlands Coffee CX Analytics — Hồ sơ HLC-CX-DA-01 (Nhóm 5 — Lớp QTKD 2)
Phụ trách: Vũ Anh Thư & Nguyễn Thu Hương

Thiết kế dùng chung cho:
- Bước 6: Dashboard Tương tác 3 Cấp độ (app/dashboard_app.py — BG6)
- Bước 7: Trợ lý AI Agent CX tiếng Việt (Tab 4 — BG7, 0% bịa số)

Nguyên tắc bất biến:
- Chỉ đọc data/clean/*.parquet và outputs/analysis/*.json (tuyệt đối không chạm data/raw/)
- Mọi phép tổng hợp dùng Bình quân gia quyền (Weighted Average)
- Không báo cáo tổng đơn/net_amount mẫu 5% là doanh thu thực tế tuyệt đối
- Khớp 100% số học với outputs/analysis/05b_full_diagnostic_results.json & BG5
"""

from __future__ import annotations

import json
import pathlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
CLEAN_DIR = ROOT / "data" / "clean"
ANALYSIS_DIR = ROOT / "outputs" / "analysis"

# Bảng màu nhận diện thương hiệu Highlands Coffee
BRAND_COLORS = {
    "red": "#B22830",
    "red_dark": "#8A1C22",
    "red_soft": "#FBEAEA",
    "brown": "#53382C",
    "brown_light": "#7A594B",
    "gold": "#E5A93B",
    "gold_soft": "#FDF6E7",
    "green": "#2E7D32",
    "green_soft": "#ECFDF5",
    "gray": "#6B7280",
    "gray_light": "#E5E7EB",
    "cream": "#FAF7F2",
    "white": "#FFFFFF",
}

ASPECTS = [
    "gia_va_gia_tri",
    "toc_do_phuc_vu",
    "gui_xe_vi_tri",
    "nhan_vien",
    "cho_ngoi_tien_ich",
    "do_uong_do_an",
    "ve_sinh",
    "khong_gian",
    "dat_hang_thanh_toan",
]

ASPECT_LABELS_VI = {
    "do_uong_do_an": "Đồ uống & Đồ ăn",
    "toc_do_phuc_vu": "Tốc độ phục vụ",
    "nhan_vien": "Thái độ & Chuyên môn NV",
    "khong_gian": "Không gian & Bầu không khí",
    "cho_ngoi_tien_ich": "Chỗ ngồi & Tiện ích",
    "ve_sinh": "Vệ sinh",
    "gia_va_gia_tri": "Giá & Giá trị cảm nhận",
    "gui_xe_vi_tri": "Gửi xe & Vị trí",
    "dat_hang_thanh_toan": "Đặt hàng, Giao hàng & TT",
}

ASPECT_SHORT_VI = {
    "gia_va_gia_tri": "Giá & Giá trị",
    "toc_do_phuc_vu": "Tốc độ phục vụ",
    "gui_xe_vi_tri": "Gửi xe & Vị trí",
    "nhan_vien": "Thái độ NV",
    "cho_ngoi_tien_ich": "Chỗ ngồi & Tiện ích",
    "do_uong_do_an": "Đồ uống & Đồ ăn",
    "ve_sinh": "Vệ sinh",
    "khong_gian": "Không gian",
    "dat_hang_thanh_toan": "Đặt hàng & TT",
}

TIME_PERIOD_OPTIONS = [
    "Toàn bộ 2024–2025",
    "Trước tăng giá (01/2024–02/2025)",
    "Sau tăng giá (03/2025–12/2025)",
    "Riêng năm 2025 (01–12/2025)",
]

HYPOTHESES_SUMMARY_TABLE = [
    {
        "Mã": "H1",
        "Lãnh đạo & Nhận định": "QLV TP.HCM: Khách phàn nàn chủ yếu vì giá; đối thủ rẻ hơn nên điểm thấp hơn (+ Đồ uống kém đi sau 01/03?)",
        "Kết luận": "BỊ BÁC BỎ",
        "Trạng thái": "rejected",
        "Bằng chứng cốt lõi": "TP.HCM: Tốc độ (9,48%) #1 nhỉnh hơn Giá (9,33%, p=0,48); trước 01/03 Highlands RẺ hơn Phúc Long (97,9) & KATINAT (98,6) nhưng vẫn thua điểm; 79,55% chê giá kèm lỗi vận hành; ngoài cụm RM07, chê đồ uống đi ngang 1,80% → 1,92%.",
    },
    {
        "Mã": "H2",
        "Lãnh đạo & Nhận định": "QLV Hà Nội: Vấn đề lớn nhất là thời gian chờ giờ cao điểm sáng, đặc biệt ở CH Văn phòng",
        "Kết luận": "ĐƯỢC ỦNG HỘ MẠNH",
        "Trạng thái": "supported",
        "Bằng chứng cốt lõi": "Cao điểm sáng CH Văn phòng HN: Mean 10,71p, P90 17,20p (+6,22p, p<0,0001), chê tốc độ 30,31% vs 4,85% (TP.HCM Văn phòng nặng tương đương: 31,21%). Khớp 19.243 review App: >12p tụt còn 3,80★ (11,9% 1–2★).",
    },
    {
        "Mã": "H3",
        "Lãnh đạo & Nhận định": "TP Đào tạo: Thái độ NV là gốc rễ; cửa hàng thay nhân sự nhiều là điểm tụt ngay",
        "Kết luận": "ỦNG HỘ MỘT PHẦN (Lag 1–2T)",
        "Trạng thái": "partial",
        "Bằng chứng cốt lõi": "NV xếp #4 tần suất (3,34%) nhưng khắc nghiệt (β=−1,043★, kéo chuỗi #2). KHÔNG tụt ngay ở Lag 0 (chê NV p=0,699) mà đánh sập đúng Lag 1–2 tháng (Lag 1: sao −0,430★, chê NV +33,93đ%, p<0,0001).",
    },
    {
        "Mã": "H4",
        "Lãnh đạo & Nhận định": "TP PT Mặt bằng: CH trong TTTM luôn điểm tốt hơn Mặt phố → ưu tiên mở TTTM",
        "Kết luận": "ỦNG HỘ CX / THIẾU P&L",
        "Trạng thái": "partial",
        "Bằng chứng cốt lõi": "TTTM (4,186★) > Mặt phố (4,084★) +0,102★ (p<0,0001), bền vững sau kiểm soát mật độ dân số 31 quận (β_rev=+0,176★), nhờ xóa sổ nỗi đau Gửi xe (0,01% vs 7,71%). Thiếu dữ liệu giá thuê/lợi nhuận để kết luận chỉ mở TTTM.",
    },
    {
        "Mã": "H5",
        "Lãnh đạo & Nhận định": "GĐ PT Chuỗi: Mở thêm CH gần CH cũ không làm giảm doanh số cửa hàng cũ",
        "Kết luận": "BỊ BÁC BỎ",
        "Trạng thái": "rejected",
        "Bằng chứng cốt lõi": "DiD bán kính ≤500m (20 CH vs 80 đối chứng >1.000m): đơn hoàn thành giảm −8,09% (p=0,0017), Xu hướng song song hợp lệ (F=1,12, p=0,3525). Độ nhạy ≤800m: −5,08% (p=0,0102).",
    },
    {
        "Mã": "H6",
        "Lãnh đạo & Nhận định": "TP Marketing: Google Maps không đáng tin vì đối thủ thuê viết spam dìm điểm",
        "Kết luận": "BỊ BÁC BỎ",
        "Trạng thái": "rejected",
        "Bằng chứng cốt lõi": "Chỉ 321 spam (0,41% chuỗi; 0,75% GMaps; 0% App/Grab/Shopee; kiểm định tay 50/50=100%). Trong đó 90,0% (289) là Seeding bơm 5★ cho 6 CH, chỉ 10% (32) dìm 1★ vào HL084. Kết luận Q1–Q6 bất biến (ρ=0,9925).",
    },
]


def _load_core_datasets_raw() -> Dict[str, Any]:
    """Đọc toàn bộ dữ liệu sạch từ data/clean/ và JSON đã kiểm chứng."""
    scorecard = pd.read_parquet(CLEAN_DIR / "store_cx_scorecard.parquet")
    panel = pd.read_parquet(CLEAN_DIR / "store_month_panel.parquet")
    comps = pd.read_parquet(CLEAN_DIR / "competitors_nearby_clean.parquet")
    ext_demo = pd.read_parquet(CLEAN_DIR / "external_district_demographics.parquet")
    ext_price = pd.read_parquet(CLEAN_DIR / "external_competitor_prices.parquet")

    # Đọc 3 bảng review và ghép 1-1 theo review_id (77.463 dòng, ~6MB trong RAM)
    r_clean = pd.read_parquet(
        CLEAN_DIR / "reviews_clean.parquet",
        columns=[
            "review_id", "store_id", "source", "stars", "review_date_est",
            "review_month", "date_precision", "text_clean", "is_text_empty",
            "order_wait_time_min", "has_owner_reply",
        ],
    )
    r_labels = pd.read_parquet(
        CLEAN_DIR / "review_labels.parquet",
        columns=["review_id", "sentiment"] + ASPECTS,
    )
    r_spam = pd.read_parquet(
        CLEAN_DIR / "reviews_spam_flags.parquet",
        columns=["review_id", "is_spam_suspected", "spam_type", "spam_reasons"],
    )

    reviews = (
        r_clean.merge(r_labels, on="review_id", how="inner")
        .merge(r_spam, on="review_id", how="inner")
        .merge(
            scorecard[["store_id", "store_name", "city", "district", "store_type", "region_manager"]],
            on="store_id",
            how="left",
        )
    )
    reviews["is_reliable_month"] = reviews["date_precision"] != "approx_year"
    reviews["is_exact_date"] = reviews["source"] != "Google Maps"
    reviews["is_rm07"] = reviews["region_manager"] == "RM07"
    reviews["is_post_hike"] = reviews["review_month"] >= "2025-03"

    # Bổ sung is_rm07 vào panel
    panel = panel.copy()
    panel["is_rm07"] = panel["region_manager"] == "RM07"

    res_05b = json.loads((ANALYSIS_DIR / "05b_full_diagnostic_results.json").read_text(encoding="utf-8"))
    res_03 = json.loads((ANALYSIS_DIR / "03_operational_results.json").read_text(encoding="utf-8"))
    res_05a = json.loads((ANALYSIS_DIR / "05a_external_and_postaudit_summary.json").read_text(encoding="utf-8"))

    # Bản đồ spam theo cửa hàng (7 CH bị tác động)
    spam_store_map: Dict[str, Dict[str, Any]] = {}
    for rec in res_03["Q7_spam"]["targeted_stores"]:
        spam_store_map[rec["store_id"]] = dict(rec)
    for sh in res_03["Q1_competitors"]["targeted_stores_shift"]:
        sid = sh["store_id"]
        if sid in spam_store_map:
            spam_store_map[sid].update({
                "bayes_all": round(float(sh["bayes_p25_all"]), 3),
                "bayes_nospam": round(float(sh["bayes_p25_nospam"]), 3),
                "bayes_delta": round(float(sh["bayes_delta"]), 3),
                "rank_all": int(sh["bayes_rank_all"]),
                "rank_nospam": int(sh["bayes_rank_nospam"]),
            })

    return {
        "scorecard": scorecard,
        "panel": panel,
        "comps": comps,
        "ext_demo": ext_demo,
        "ext_price": ext_price,
        "reviews": reviews,
        "res_05b": res_05b,
        "res_03": res_03,
        "res_05a": res_05a,
        "spam_store_map": spam_store_map,
    }


try:
    import streamlit as st

    @st.cache_data(show_spinner="Đang nạp bộ dữ liệu chuẩn Golden Dataset Highlands Coffee...")
    def load_all_data() -> Dict[str, Any]:
        return _load_core_datasets_raw()

except Exception:
    def load_all_data() -> Dict[str, Any]:
        return _load_core_datasets_raw()


def get_filter_defaults(data: Dict[str, Any]) -> Dict[str, Any]:
    sc = data["scorecard"]
    return {
        "cities": sorted(sc["city"].unique().tolist()),
        "store_types": sorted(sc["store_type"].unique().tolist()),
        "region_managers": sorted(sc["region_manager"].unique().tolist()),
        "sources": ["Google Maps", "App Highlands", "GrabFood", "ShopeeFood"],
        "time_period": TIME_PERIOD_OPTIONS[0],
        "exclude_spam": True,
        "reliable_months_only": True,
    }


def is_full_default_scope(
    data: Dict[str, Any],
    cities: List[str],
    store_types: List[str],
    region_managers: List[str],
    sources: List[str],
    time_period: str,
) -> bool:
    d = get_filter_defaults(data)
    return (
        set(cities) == set(d["cities"])
        and set(store_types) == set(d["store_types"])
        and set(region_managers) == set(d["region_managers"])
        and set(sources) == set(d["sources"])
        and time_period == TIME_PERIOD_OPTIONS[0]
    )


def apply_filters(
    data: Dict[str, Any],
    cities: List[str],
    store_types: List[str],
    region_managers: List[str],
    sources: List[str],
    time_period: str,
    exclude_spam: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Lọc đồng bộ scorecard, panel và reviews theo bộ lọc toàn cục."""
    sc = data["scorecard"]
    sc_f = sc[
        sc["city"].isin(cities)
        & sc["store_type"].isin(store_types)
        & sc["region_manager"].isin(region_managers)
    ].copy()
    valid_store_ids = set(sc_f["store_id"].tolist())

    panel = data["panel"]
    panel_f = panel[panel["store_id"].isin(valid_store_ids)].copy()

    rev = data["reviews"]
    rev_f = rev[rev["store_id"].isin(valid_store_ids) & rev["source"].isin(sources)].copy()
    if exclude_spam:
        rev_f = rev_f[~rev_f["is_spam_suspected"]]

    if time_period == "Trước tăng giá (01/2024–02/2025)":
        rev_f = rev_f[rev_f["review_month"] <= "2025-02"]
        panel_f = panel_f[panel_f["month"] <= "2025-02"]
    elif time_period == "Sau tăng giá (03/2025–12/2025)":
        rev_f = rev_f[rev_f["review_month"] >= "2025-03"]
        panel_f = panel_f[panel_f["month"] >= "2025-03"]
    elif time_period == "Riêng năm 2025 (01–12/2025)":
        rev_f = rev_f[rev_f["review_month"] >= "2025-01"]
        panel_f = panel_f[panel_f["month"] >= "2025-01"]

    return sc_f, panel_f, rev_f


def compute_dynamic_bayesian(
    rev_f: pd.DataFrame,
    sc_f: pd.DataFrame,
    exclude_spam: bool,
    full_default: bool,
    data: Dict[str, Any],
) -> pd.DataFrame:
    """
    Tính điểm Bayesian Average cho các cửa hàng đang lọc.
    - Khi ở phạm vi mặc định toàn chuỗi: dùng đúng kết quả chuẩn khóa cứng trong scorecard (khớp 100% BG5).
    - Khi người dùng lọc phân khúc/kênh/giai đoạn: tính lại Bayesian Average bằng Weighted Prior C & m=P25(n) trên phạm vi đang chọn.
    """
    out = sc_f.copy()
    if full_default:
        out["active_bayes_stars"] = out["bayesian_stars_nospam"] if exclude_spam else out["bayesian_stars"]
        out["active_n_reviews"] = out["n_reviews_nospam"] if exclude_spam else out["n_reviews"]
        out["active_gap_vs_comp"] = out["rating_gap_vs_comp_nospam"] if exclude_spam else out["rating_gap_vs_comp"]
        out["active_neg_ai_pct"] = out["neg_ai_pct_ns"] if exclude_spam else out["neg_ai_pct"]
        return out

    if len(rev_f) == 0:
        out["active_bayes_stars"] = np.nan
        out["active_n_reviews"] = 0
        out["active_gap_vs_comp"] = np.nan
        out["active_neg_ai_pct"] = np.nan
        return out

    C = float(rev_f["stars"].mean())
    agg = rev_f.groupby("store_id").agg(
        active_n_reviews=("review_id", "count"),
        stars_sum=("stars", "sum"),
        neg_ai_cnt=("sentiment", lambda s: int((s == "Tiêu cực").sum())),
        ne_cnt=("is_text_empty", lambda s: int((~s).sum())),
    ).reset_index()
    out = out.merge(agg, on="store_id", how="left")
    out["active_n_reviews"] = out["active_n_reviews"].fillna(0).astype(int)
    out["stars_sum"] = out["stars_sum"].fillna(0.0)
    out["ne_cnt"] = out["ne_cnt"].fillna(0).astype(int)
    out["neg_ai_cnt"] = out["neg_ai_cnt"].fillna(0).astype(int)
    m = max(10.0, float(np.percentile(out["active_n_reviews"], 25)))
    out["active_bayes_stars"] = (out["stars_sum"] + m * C) / (out["active_n_reviews"] + m)
    out["active_gap_vs_comp"] = out["active_bayes_stars"] - out["comp_avg_rating"]
    out["active_neg_ai_pct"] = np.where(out["ne_cnt"] > 0, out["neg_ai_cnt"] / out["ne_cnt"] * 100.0, np.nan)
    return out


def compute_strategic_kpis(
    data: Dict[str, Any],
    sc_dyn: pd.DataFrame,
    panel_f: pd.DataFrame,
    rev_f: pd.DataFrame,
    exclude_spam: bool,
    full_default: bool,
) -> Dict[str, Any]:
    """Tính 5 thẻ KPI cấp Chiến lược (Trang 1), đảm bảo khớp 100% BG5 khi ở mặc định."""
    res03 = data["res_03"]
    res05b = data["res_05b"]

    # 1. Bayesian Stars & Gap vs đối thủ (152 CH có đối thủ)
    comp_sub = sc_dyn[sc_dyn["comp_avg_rating"].notna() & sc_dyn["active_bayes_stars"].notna()]
    if full_default:
        q1_block = res03["Q1_competitors"]["without_spam_sensitivity" if exclude_spam else "with_spam"]["overall_bayes_p25"]
        hl_bayes = float(q1_block["hl_mean"])
        comp_mean = float(q1_block["comp_mean"])
        gap_mean = float(q1_block["gap_mean"])
        pct_below = float(q1_block["pct_hl_below_comp"])
        n_paired = int(q1_block["n_stores"])
    else:
        n_paired = int(len(comp_sub))
        hl_bayes = float(sc_dyn["active_bayes_stars"].mean()) if len(sc_dyn) else np.nan
        comp_mean = float(comp_sub["comp_avg_rating"].mean()) if n_paired else np.nan
        gap_mean = float(comp_sub["active_gap_vs_comp"].mean()) if n_paired else np.nan
        pct_below = float((comp_sub["active_gap_vs_comp"] < 0).mean() * 100.0) if n_paired else np.nan

    # 2. % Tiêu cực AI (trên đánh giá có nội dung)
    rev_ne = rev_f[~rev_f["is_text_empty"]]
    n_text = int(len(rev_ne))
    neg_ai_cnt = int((rev_ne["sentiment"] == "Tiêu cực").sum()) if n_text else 0
    mix_ai_cnt = int((rev_ne["sentiment"] == "Hỗn hợp").sum()) if n_text else 0
    neg_ai_pct = round(neg_ai_cnt / n_text * 100.0, 2) if n_text else 0.0
    mix_ai_pct = round(mix_ai_cnt / n_text * 100.0, 2) if n_text else 0.0

    # 3. Thời gian chờ P90 giờ cao điểm sáng
    # Ở mặc định toàn chuỗi nêu rõ nút thắt P90 CH Văn phòng HN (17,20p) & TB P90 cao điểm sáng toàn bộ 160 CH
    hn_vp_p90 = float(res03["Q3_H2_wait_time"]["tests"]["hn_peak_office_p90"])
    if len(sc_dyn) > 0 and sc_dyn["morning_peak_wait_p90"].notna().any():
        # Bình quân gia quyền theo số đơn hợp lệ có wait_time (từ panel) hoặc TB P90 các CH đang lọc
        p_wt = panel_f.groupby("store_id")["wait_time_n"].sum().reset_index()
        m_wt = sc_dyn[["store_id", "morning_peak_wait_p90", "wait_p90"]].merge(p_wt, on="store_id", how="left")
        m_wt["wait_time_n"] = m_wt["wait_time_n"].fillna(1.0)
        valid_m = m_wt[m_wt["morning_peak_wait_p90"].notna()]
        filtered_peak_p90 = float(np.average(valid_m["morning_peak_wait_p90"], weights=valid_m["wait_time_n"])) if len(valid_m) else np.nan
        max_peak_p90 = float(valid_m["morning_peak_wait_p90"].max()) if len(valid_m) else np.nan
    else:
        filtered_peak_p90 = np.nan
        max_peak_p90 = np.nan

    # 4. Tăng trưởng AOV & Sản lượng Same-Store YoY sau 01/03/2025 (mẫu 5% — chỉ báo %)
    yoy_q5 = res03["Q5_price_hike_pvm"]["yoy_mar_dec_2025_vs_2024"]
    pvm_q5 = res03["Q5_price_hike_pvm"]["pvm_yoy_mar_dec"]

    # 5. Số CH Báo động đỏ (theo tiêu chí BG1 xấu đi rõ rệt) & cụm RM07
    det_cnt = int((sc_dyn["is_deteriorating_bg1"] == True).sum()) if len(sc_dyn) else 0
    rm07_det_cnt = int(((sc_dyn["is_deteriorating_bg1"] == True) & (sc_dyn["region_manager"] == "RM07")).sum()) if len(sc_dyn) else 0
    rm07_total_in_scope = int((sc_dyn["region_manager"] == "RM07").sum()) if len(sc_dyn) else 0

    return {
        "n_stores": int(len(sc_dyn)),
        "n_paired_stores": n_paired,
        "n_reviews_total": int(len(rev_f)),
        "n_reviews_text": n_text,
        "hl_bayes_stars": round(hl_bayes, 3) if pd.notna(hl_bayes) else None,
        "comp_avg_stars": round(comp_mean, 3) if pd.notna(comp_mean) else None,
        "gap_vs_comp": round(gap_mean, 3) if pd.notna(gap_mean) else None,
        "pct_below_comp": round(pct_below, 1) if pd.notna(pct_below) else None,
        "neg_ai_pct": neg_ai_pct,
        "neg_ai_cnt": neg_ai_cnt,
        "mix_ai_pct": mix_ai_pct,
        "hn_office_peak_p90": round(hn_vp_p90, 2),
        "filtered_peak_p90": round(filtered_peak_p90, 2) if pd.notna(filtered_peak_p90) else None,
        "max_peak_p90": round(max_peak_p90, 2) if pd.notna(max_peak_p90) else None,
        "sss_orders_yoy_pct": round(float(yoy_q5["orders_change_pct"]), 2),
        "sss_aov_yoy_pct": round(float(yoy_q5["aov_change_pct"]), 2),
        "sss_aov_pre": int(round(float(yoy_q5["pre"]["completed_aov"]))),
        "sss_aov_post": int(round(float(yoy_q5["post"]["completed_aov"]))),
        "pvm_gross_rev_pct": round(float(pvm_q5["gross_rev_change_pct"]), 2),
        "pvm_vol_pp": round(float(pvm_q5["volume_effect_pp_of_rev0"]), 2),
        "pvm_price_pp": round(float(pvm_q5["price_effect_pp_of_rev0"]), 2),
        "pvm_mix_pp": round(float(pvm_q5["mix_effect_pp_of_rev0"]), 2),
        "deteriorating_count": det_cnt,
        "rm07_deteriorating_count": rm07_det_cnt,
        "rm07_total_in_scope": rm07_total_in_scope,
        "spam_removed_count": 321 if (exclude_spam and full_default) else int(data["reviews"]["is_spam_suspected"].sum() if exclude_spam else 0),
        "approx_year_total": int((~data["reviews"]["is_reliable_month"]).sum()),
        "n_deteriorating_bg5": int(res05b["Q4_trends_and_store_ranking"]["n_deteriorating_stores"]),
    }


def compute_city_brand_comparison(
    data: Dict[str, Any],
    sc_dyn: pd.DataFrame,
    exclude_spam: bool,
    full_default: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Trả về bảng so sánh Highlands vs Đối thủ theo Thành phố và theo Thương hiệu đối thủ."""
    res03 = data["res_03"]
    if full_default:
        q1_block = res03["Q1_competitors"]["without_spam_sensitivity" if exclude_spam else "with_spam"]
        city_rows = []
        for c_name, vals in q1_block["by_city"].items():
            city_rows.append({
                "Thành phố": c_name,
                "Số CH": int(vals["n_stores"]),
                "Highlands (Bayes★)": round(float(vals["hl_mean"]), 3),
                "Đối thủ TB★": round(float(vals["comp_mean"]), 3),
                "Chênh lệch (Gap)": round(float(vals["gap_mean"]), 3),
                "% CH < Đối thủ": round(float(vals["pct_hl_below_comp"]), 1),
                "p-value": float(vals["t_p"]),
            })
        df_city = pd.DataFrame(city_rows).sort_values("Chênh lệch (Gap)")

        brand_rows = []
        for b_name, vals in q1_block["by_brand"].items():
            brand_rows.append({
                "Thương hiệu đối thủ": b_name,
                "Số CH cạnh tranh": int(vals["n_stores"]),
                "Highlands (Bayes★)": round(float(vals["hl_mean"]), 3),
                "Đối thủ TB★": round(float(vals["comp_mean"]), 3),
                "Chênh lệch (Gap)": round(float(vals["gap_mean"]), 3),
                "p-value": float(vals["t_p"]),
                "Trọng tâm": "Đối thủ chính" if b_name in ("Phúc Long", "KATINAT") else "Đối thủ khác",
            })
        df_brand = pd.DataFrame(brand_rows).sort_values("Chênh lệch (Gap)")
        return df_city, df_brand

    # Tính động theo bộ lọc đang chọn
    paired = sc_dyn[sc_dyn["comp_avg_rating"].notna() & sc_dyn["active_bayes_stars"].notna()]
    city_rows = []
    for c_name, g in paired.groupby("city"):
        city_rows.append({
            "Thành phố": c_name,
            "Số CH": int(len(g)),
            "Highlands (Bayes★)": round(float(g["active_bayes_stars"].mean()), 3),
            "Đối thủ TB★": round(float(g["comp_avg_rating"].mean()), 3),
            "Chênh lệch (Gap)": round(float(g["active_gap_vs_comp"].mean()), 3),
            "% CH < Đối thủ": round(float((g["active_gap_vs_comp"] < 0).mean() * 100.0), 1),
            "p-value": np.nan,
        })
    df_city = pd.DataFrame(city_rows).sort_values("Chênh lệch (Gap)") if city_rows else pd.DataFrame()

    comps_f = data["comps"].merge(
        sc_dyn[["store_id", "active_bayes_stars"]], on="store_id", how="inner"
    )
    comps_f = comps_f[comps_f["active_bayes_stars"].notna()]
    brand_rows = []
    for b_name, g in comps_f.groupby("competitor_brand"):
        g_st = g.groupby("store_id").agg(hl=("active_bayes_stars", "first"), cp=("competitor_rating", "mean"))
        brand_rows.append({
            "Thương hiệu đối thủ": b_name,
            "Số CH cạnh tranh": int(len(g_st)),
            "Highlands (Bayes★)": round(float(g_st["hl"].mean()), 3),
            "Đối thủ TB★": round(float(g_st["cp"].mean()), 3),
            "Chênh lệch (Gap)": round(float((g_st["hl"] - g_st["cp"]).mean()), 3),
            "p-value": np.nan,
            "Trọng tâm": "Đối thủ chính" if b_name in ("Phúc Long", "KATINAT") else "Đối thủ khác",
        })
    df_brand = pd.DataFrame(brand_rows).sort_values("Chênh lệch (Gap)") if brand_rows else pd.DataFrame()
    return df_city, df_brand


def compute_monthly_rm07_series(
    rev_f: pd.DataFrame,
    reliable_months_only: bool = True,
) -> pd.DataFrame:
    """Chuỗi thời gian 24 tháng tách rõ 151 CH nền (ngoài RM07) vs 9 CH cụm RM07."""
    df = rev_f[rev_f["is_reliable_month"]].copy() if reliable_months_only else rev_f.copy()
    if len(df) == 0:
        return pd.DataFrame()

    rows = []
    for m, gm in df.groupby("review_month"):
        ne_m = gm[~gm["is_text_empty"]]
        rec: Dict[str, Any] = {
            "month": str(m),
            "n_all": int(len(gm)),
            "stars_all": round(float(gm["stars"].mean()), 3),
            "price_neg_all": round(float((ne_m["gia_va_gia_tri"] == -1).mean() * 100.0), 2) if len(ne_m) else np.nan,
            "drink_neg_all": round(float((ne_m["do_uong_do_an"] == -1).mean() * 100.0), 2) if len(ne_m) else np.nan,
        }
        for grp_lbl, flag in [("rm07", True), ("non_rm07", False)]:
            gg = gm[gm["is_rm07"] == flag]
            gn = gg[~gg["is_text_empty"]]
            rec[f"n_{grp_lbl}"] = int(len(gg))
            rec[f"stars_{grp_lbl}"] = round(float(gg["stars"].mean()), 3) if len(gg) >= 3 else np.nan
            rec[f"price_neg_{grp_lbl}"] = round(float((gn["gia_va_gia_tri"] == -1).mean() * 100.0), 2) if len(gn) >= 3 else np.nan
            rec[f"drink_neg_{grp_lbl}"] = round(float((gn["do_uong_do_an"] == -1).mean() * 100.0), 2) if len(gn) >= 3 else np.nan
        rows.append(rec)
    return pd.DataFrame(rows).sort_values("month").reset_index(drop=True)


def compute_aspect_pareto(rev_f: pd.DataFrame, data: Dict[str, Any]) -> pd.DataFrame:
    """Tính bảng Pareto 9 khía cạnh động theo bộ lọc + gắn hệ số OLS chuẩn từ 05b."""
    ne = rev_f[~rev_f["is_text_empty"]]
    n = len(ne)
    ols_map = {x["aspect"]: x for x in data["res_05b"]["Q2_aspects_and_star_impact"]["ols_star_impact_nospam"]["aspects"]}
    rows = []
    total_neg = sum(int((ne[a] == -1).sum()) for a in ASPECTS) if n else 0
    for a in ASPECTS:
        neg_c = int((ne[a] == -1).sum()) if n else 0
        pos_c = int((ne[a] == 1).sum()) if n else 0
        mix_c = int((ne[a] == 2).sum()) if n else 0
        ment = neg_c + pos_c + mix_c
        o = ols_map[a]
        rows.append({
            "aspect": a,
            "Khía cạnh": ASPECT_LABELS_VI[a],
            "Tên ngắn": ASPECT_SHORT_VI[a],
            "Lượt chê": neg_c,
            "Lượt khen": pos_c,
            "% Chê / tổng review": round(neg_c / n * 100.0, 2) if n else 0.0,
            "% Chê / lượt nhắc": round(neg_c / ment * 100.0, 2) if ment else 0.0,
            "Tỷ trọng Pareto (%)": round(neg_c / total_neg * 100.0, 2) if total_neg else 0.0,
            "β_neg OLS (sao/lượt)": float(o["beta_neg"]),
            "Kéo tụt sao chuỗi": float(o["expected_chain_star_drag"]),
        })
    df = pd.DataFrame(rows).sort_values("Lượt chê", ascending=False).reset_index(drop=True)
    df["Tích lũy Pareto (%)"] = df["Tỷ trọng Pareto (%)"].cumsum().clip(upper=100.0).round(2)
    return df


def compute_storetype_aspect_heatmap(rev_f: pd.DataFrame) -> pd.DataFrame:
    """Tính ma trận tỷ lệ phàn nàn (%) theo Loại hình × 9 Khía cạnh."""
    ne = rev_f[~rev_f["is_text_empty"]]
    if len(ne) == 0:
        return pd.DataFrame()
    order_types = ["Văn phòng", "Sân bay/Bến xe", "Mặt phố", "Siêu thị", "TTTM"]
    present = [t for t in order_types if t in set(ne["store_type"].unique())]
    rows = []
    for stype in present:
        g = ne[ne["store_type"] == stype]
        rec = {"Loại hình": stype, "n": int(len(g))}
        for a in ASPECTS:
            rec[ASPECT_SHORT_VI[a]] = round(float((g[a] == -1).mean() * 100.0), 2)
        rows.append(rec)
    return pd.DataFrame(rows).set_index("Loại hình")


def compute_region_manager_summary(sc_dyn: pd.DataFrame) -> pd.DataFrame:
    """Tổng hợp hiệu suất theo Quản lý vùng (RM01–RM10) bằng Bình quân gia quyền."""
    if len(sc_dyn) == 0:
        return pd.DataFrame()
    rows = []
    for rm, g in sc_dyn.groupby("region_manager"):
        w = g["active_n_reviews"].clip(lower=1)
        bayes_w = float(np.average(g["active_bayes_stars"].dropna(), weights=w.loc[g["active_bayes_stars"].notna()])) if g["active_bayes_stars"].notna().any() else np.nan
        delta_h = g["delta_h2_h1"].dropna()
        rows.append({
            "Quản lý vùng": rm,
            "Thành phố chính": g["city"].mode().iloc[0] if len(g) else "",
            "Số CH": int(len(g)),
            "CH xấu đi rõ rệt": int((g["is_deteriorating_bg1"] == True).sum()),
            "Bayesian★ (gia quyền)": round(bayes_w, 3) if pd.notna(bayes_w) else np.nan,
            "Biến động H1→H2/2025": round(float(delta_h.mean()), 3) if len(delta_h) else np.nan,
            "Nghỉ việc TB (%)": round(float(g["turnover_weighted_pct"].mean()), 2),
            "Chờ P90 TB (phút)": round(float(g["wait_p90"].mean()), 2),
            "Điểm CX TB (/100)": round(float(g["cx_score_100"].mean()), 1),
        })
    return pd.DataFrame(rows).sort_values("Biến động H1→H2/2025").reset_index(drop=True)


def get_store_drilldown(
    data: Dict[str, Any],
    store_id: str,
    exclude_spam: bool = True,
    reliable_months_only: bool = True,
) -> Dict[str, Any]:
    """Lấy toàn bộ hồ sơ khoan sâu cho 1 cửa hàng cụ thể (Trang 3 & AI Agent Bước 7)."""
    sc = data["scorecard"]
    row = sc[sc["store_id"] == store_id].iloc[0]
    rev_all = data["reviews"]
    rev_st = rev_all[rev_all["store_id"] == store_id].copy()
    if exclude_spam:
        rev_st = rev_st[~rev_st["is_spam_suspected"]]

    rev_ne_st = rev_st[~rev_st["is_text_empty"]]
    chain_ne = rev_all[(~rev_all["is_text_empty"]) & (~rev_all["is_spam_suspected"] if exclude_spam else True)]

    # So sánh 9 khía cạnh của quán vs trung bình chuỗi
    aspect_cmp = []
    for a in ASPECTS:
        st_rate = round(float((rev_ne_st[a] == -1).mean() * 100.0), 2) if len(rev_ne_st) else 0.0
        ch_rate = round(float((chain_ne[a] == -1).mean() * 100.0), 2) if len(chain_ne) else 0.0
        aspect_cmp.append({
            "aspect": a,
            "Khía cạnh": ASPECT_SHORT_VI[a],
            "Cửa hàng (%)": st_rate,
            "TB Chuỗi (%)": ch_rate,
            "Chênh lệch (đ%)": round(st_rate - ch_rate, 2),
        })
    df_aspect_cmp = pd.DataFrame(aspect_cmp)

    # Chuỗi 24 tháng của quán (sao tháng tin cậy + turnover từ panel)
    rev_ts = rev_st[rev_st["is_reliable_month"]].copy() if reliable_months_only else rev_st.copy()
    m_rev = rev_ts.groupby("review_month").agg(
        n_reviews=("review_id", "count"),
        avg_stars=("stars", "mean"),
    ).reset_index().rename(columns={"review_month": "month"})
    p_st = data["panel"][data["panel"]["store_id"] == store_id][
        ["month", "turnover_rate", "avg_tenure_months", "wait_time_p90", "morning_peak_wait_p90"]
    ].copy()
    p_st["turnover_pct"] = (p_st["turnover_rate"] * 100.0).round(2)
    df_monthly = p_st.merge(m_rev, on="month", how="left").sort_values("month").reset_index(drop=True)

    # Đối thủ lân cận của quán
    comps_st = data["comps"][data["comps"]["store_id"] == store_id].sort_values("distance_m")

    # Trích các review Tiêu cực / Hỗn hợp gần nhất
    neg_reviews = rev_ne_st[rev_ne_st["sentiment"].isin(["Tiêu cực", "Hỗn hợp"])].sort_values(
        ["review_date_est", "stars"], ascending=[False, True]
    ).copy()

    return {
        "profile": row.to_dict(),
        "spam_info": data["spam_store_map"].get(store_id),
        "aspect_comparison": df_aspect_cmp,
        "monthly_series": df_monthly,
        "competitors_nearby": comps_st,
        "negative_mixed_reviews": neg_reviews,
        "n_reviews_active": int(len(rev_st)),
    }


def build_auto_minto_summary(kpis: Dict[str, Any], df_pareto: pd.DataFrame, scope_label: str) -> List[str]:
    """Sinh khối nhận định tự động theo chuẩn Minto Answer First khớp 100% dữ liệu đang lọc."""
    bullets: List[str] = []
    if kpis["hl_bayes_stars"] is not None and kpis["gap_vs_comp"] is not None:
        direction = "thấp hơn" if kpis["gap_vs_comp"] < 0 else "cao hơn"
        bullets.append(
            f"**Vị thế cạnh tranh ({scope_label}):** Điểm Bayesian trung bình đạt **{kpis['hl_bayes_stars']:.3f}★**, "
            f"{direction} đối thủ lân cận **{kpis['gap_vs_comp']:+.3f}★** ({kpis['pct_below_comp']:.1f}% trong {kpis['n_paired_stores']} CH có đối thủ đang thấp hơn đối thủ)."
        )
    if len(df_pareto) >= 2:
        top1, top2 = df_pareto.iloc[0], df_pareto.iloc[1]
        bullets.append(
            f"**Trọng tâm phàn nàn AI ({kpis['n_reviews_text']:,} review có nội dung):** Hai nỗi đau lớn nhất là "
            f"**{top1['Khía cạnh']} ({top1['% Chê / tổng review']:.2f}%)** và **{top2['Khía cạnh']} ({top2['% Chê / tổng review']:.2f}%)**, "
            f"chiếm **{top1['Tỷ trọng Pareto (%)'] + top2['Tỷ trọng Pareto (%)']:.1f}%** tổng lượt chê trong phạm vi đang xem."
        )
    if kpis["rm07_deteriorating_count"] > 0:
        bullets.append(
            f"**Cảnh báo cụm suy thoái H2/2025:** Có **{kpis['deteriorating_count']} CH** đạt ngưỡng xấu đi rõ rệt (BG1), "
            f"trong đó **{kpis['rm07_deteriorating_count']}/{kpis['rm07_total_in_scope']} CH thuộc cụm Quản lý vùng RM07 (TP.HCM)** tụt mạnh ngay sau cú sốc nghỉ việc tháng 05/2025."
        )
    else:
        bullets.append(
            f"**Xu hướng ổn định:** Phạm vi đang lọc ghi nhận **{kpis['deteriorating_count']} CH** đạt ngưỡng xấu đi rõ rệt (BG1); "
            f"cần theo dõi sát thời gian chờ cao điểm sáng P90 (TB phạm vi **{kpis['filtered_peak_p90']}p**, ngưỡng gãy hài lòng `8,0p`)."
        )
    return bullets
