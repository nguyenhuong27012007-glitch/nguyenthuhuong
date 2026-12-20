# -*- coding: utf-8 -*-
"""
AI Agent Trợ lý Trải nghiệm Khách hàng (CX) tiếng Việt — Kiến trúc 3 Lớp Chống Bịa Số (BG7)
Dự án: Highlands Coffee CX Analytics — Hồ sơ HLC-CX-DA-01 (Nhóm 5 — Lớp QTKD 2)
Phụ trách chính: Vũ Anh Thư & Nguyễn Thu Hương

Kiến trúc 3 lớp chuẩn DA301:
- Lớp 1 (Read-Only Data Sandbox): app/data_loader.py -> data/clean/*.parquet & outputs/analysis/*.json
- Lớp 2 (11 Deterministic Tools): Toàn bộ tính toán số, xếp hạng, trích review chạy 100% bằng Python/Pandas ngoài LLM
- Lớp 3 (Router/Planner + Guardrails + Minto Narrator): gemini-3.1-flash-lite (temperature=0)
  với 2 phiên bản kiểm thử:
  * v1_basic      : Prompt cơ bản Vòng 1 (chưa có Guardrails cứng & chuẩn Minto 3 phần)
  * v2_guardrailed: Bản chốt Vòng 2 & Production (5 nhóm Guardrail chống bẫy + Minto Answer First + Nhãn cấp độ bằng chứng)
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import time
import unicodedata
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types

from app.data_loader import (
    ASPECTS,
    ASPECT_LABELS_VI,
    ASPECT_SHORT_VI,
    HYPOTHESES_SUMMARY_TABLE,
    _load_core_datasets_raw,
    compute_aspect_pareto,
    compute_city_brand_comparison,
    compute_region_manager_summary,
    compute_strategic_kpis,
    get_filter_defaults,
    get_store_drilldown,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL_ID = "gemini-3.1-flash-lite"


def _strip_accents(text: str) -> str:
    s = unicodedata.normalize("NFD", str(text).lower())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return s.replace("đ", "d")


def _to_json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if (np.isnan(obj) or np.isinf(obj)) else round(float(obj), 4)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, pd.Timestamp):
        return str(obj)[:10]
    if obj is None:
        return None
    try:
        if pd.isna(obj):
            return None
    except Exception:
        pass
    return obj


# =============================================================================
# LỚP 2: BỘ 11 DETERMINISTIC TOOLS (100% PYTHON/PANDAS — 0% LLM TÍNH NHẨM)
# =============================================================================
class CXToolRegistry:
    """Bộ 11 công cụ xác định chạy trực tiếp trên Golden Dataset & JSON đã đối soát."""

    def __init__(self, data: Optional[Dict[str, Any]] = None):
        self.data = data if data is not None else _load_core_datasets_raw()
        self.valid_stores = set(self.data["scorecard"]["store_id"].tolist())

    # --- Tool 1 ---
    def get_chain_overview(self, exclude_spam: bool = True) -> Dict[str, Any]:
        """DÙNG CHO MỌI CÂU HỎI Q1: tổng quan 160 cửa hàng, chênh lệch điểm Bayesian vs đối thủ lân cận theo toàn chuỗi (152 CH), theo 5 thành phố (TP.HCM, Hà Nội, Hải Phòng, Đà Nẵng, Cần Thơ), theo 3 vòng bán kính (≤200m, 201–500m, >500m), theo thương hiệu Phúc Long & KATINAT, phân bố cảm xúc AI (77.116 / 77.437 dòng có nội dung) và tương quan mật độ dân số 31 quận."""
        res03 = self.data["res_03"]
        res05b = self.data["res_05b"]
        q1_key = "without_spam_sensitivity" if exclude_spam else "with_spam"
        q1_blk = res03["Q1_competitors"][q1_key]
        sent = res05b["Q2_aspects_and_star_impact"]["sentiment_distribution_nospam" if exclude_spam else "sentiment_distribution"]
        da = res05b["Q1_competitors_and_density"]["district_density_analysis"]

        by_city = {
            c: {
                "n_stores": int(v["n_stores"]),
                "hl_bayes": round(float(v["hl_mean"]), 3),
                "comp_avg": round(float(v["comp_mean"]), 3),
                "gap": round(float(v["gap_mean"]), 3),
                "pct_below_comp": round(float(v["pct_hl_below_comp"]), 1),
                "p_value": round(float(v["t_p"]), 4),
            }
            for c, v in q1_blk["by_city"].items()
        }
        return _to_json_safe({
            "evidence_level": "Observation & Analytical Finding",
            "scope": "160 cửa hàng Highlands Coffee (01/01/2024–31/12/2025)",
            "exclude_spam": exclude_spam,
            "total_clean_reviews_including_26_empty": 77142 if exclude_spam else 77463,
            "non_empty_ai_labeled_reviews": 77116 if exclude_spam else 77437,
            "empty_text_reviews_excluded_from_ai": 26,
            "q1_overall_152_paired": {
                "n_stores": int(q1_blk["overall_bayes_p25"]["n_stores"]),
                "hl_bayesian_stars": round(float(q1_blk["overall_bayes_p25"]["hl_mean"]), 3),
                "comp_avg_stars": round(float(q1_blk["overall_bayes_p25"]["comp_mean"]), 3),
                "gap_vs_comp": round(float(q1_blk["overall_bayes_p25"]["gap_mean"]), 3),
                "ci95": [round(float(q1_blk["overall_bayes_p25"]["ci95_low"]), 3), round(float(q1_blk["overall_bayes_p25"]["ci95_high"]), 3)],
                "pct_below_comp": round(float(q1_blk["overall_bayes_p25"]["pct_hl_below_comp"]), 1),
                "p_value": float(q1_blk["overall_bayes_p25"]["t_p"]),
                "note_limit": "competitors_nearby không có số lượng review đối thủ để hiệu chỉnh Bayesian 2 phía.",
            },
            "q1_vs_key_competitors_with_spam": {
                "Phúc Long": {
                    "n_stores": int(res03["Q1_competitors"]["with_spam"]["by_brand"]["Phúc Long"]["n_stores"]),
                    "gap": round(float(res03["Q1_competitors"]["with_spam"]["by_brand"]["Phúc Long"]["gap_mean"]), 3),
                    "p_value": round(float(res03["Q1_competitors"]["with_spam"]["by_brand"]["Phúc Long"]["t_p"]), 4),
                },
                "KATINAT": {
                    "n_stores": int(res03["Q1_competitors"]["with_spam"]["by_brand"]["KATINAT"]["n_stores"]),
                    "gap": round(float(res03["Q1_competitors"]["with_spam"]["by_brand"]["KATINAT"]["gap_mean"]), 3),
                    "p_value": round(float(res03["Q1_competitors"]["with_spam"]["by_brand"]["KATINAT"]["t_p"]), 4),
                },
            },
            "q1_by_distance_band_with_spam": {
                k: {
                    "n_stores": int(v["n_stores"]),
                    "gap": round(float(v["gap_mean"]), 3),
                    "pct_below": round(float(v["pct_hl_below_comp"]), 1),
                    "p_value": float(v["t_p"]),
                }
                for k, v in res03["Q1_competitors"]["with_spam"]["by_distance_band"].items()
            },
            "q1_by_city": by_city,
            "sentiment_distribution": sent,
            "district_density_31_districts": {
                "spearman_density_vs_stars_rho": da["spearman_density_vs_bayesian_stars"]["rho"],
                "spearman_density_vs_stars_p": round(float(da["spearman_density_vs_bayesian_stars"]["p"]), 4),
                "spearman_density_vs_gap_rho": da["spearman_density_vs_rating_gap"]["rho"],
                "spearman_density_vs_gap_p": round(float(da["spearman_density_vs_rating_gap"]["p"]), 4),
                "ols_stars_log_density_p": round(float(da["ols_stars_log_density_p"]), 4),
                "conclusion": "Mật độ dân số quận KHÔNG có mối liên hệ có ý nghĩa thống kê với điểm sao hay khoảng cách so với đối thủ.",
            },
            "deteriorating_stores_bg1": {
                "total": 16,
                "rm07_count": 8,
                "rm07_total": 9,
            },
            "orders_sample_5pct_rule": "orders.csv là mẫu ngẫu nhiên 5% — tuyệt đối không báo cáo tổng net_amount hay tổng số đơn tuyệt đối là doanh thu/sản lượng thật của chuỗi.",
        })

    # --- Tool 2 ---
    def get_store_profile(self, store_id: str, exclude_spam: bool = True) -> Dict[str, Any]:
        """Lấy hồ sơ chi tiết của 1 cửa hàng cụ thể theo mã (VD: HL017, HL048, HL084, HL132) gồm điểm Bayesian, CX, PS_i, chờ P90, nghỉ việc, Top 3 nỗi đau, cờ spam và 3 trích dẫn review thật."""
        sid = str(store_id).strip().upper().replace("-", "")
        if sid not in self.valid_stores:
            return {
                "found": False,
                "evidence_level": "Ngoài phạm vi dữ liệu",
                "error_code": "INVALID_STORE_ID",
                "message": f"Mã cửa hàng '{store_id}' KHÔNG tồn tại trong hệ thống 160 cửa hàng Highlands Coffee (phạm vi hợp lệ: HL001 đến HL160).",
            }
        dd = get_store_drilldown(self.data, sid, exclude_spam=exclude_spam, reliable_months_only=True)
        p = dd["profile"]
        df_ac = dd["aspect_comparison"].sort_values("Cửa hàng (%)", ascending=False)
        top3_pains = df_ac.head(3)[["Khía cạnh", "Cửa hàng (%)", "TB Chuỗi (%)"]].to_dict(orient="records")
        quotes = []
        for _, q in dd["negative_mixed_reviews"].head(3).iterrows():
            quotes.append({
                "review_id": q["review_id"],
                "month": str(q["review_month"]),
                "source": q["source"],
                "stars": int(q["stars"]),
                "sentiment": q["sentiment"],
                "text": q["text_clean"],
            })
        return _to_json_safe({
            "found": True,
            "evidence_level": "Observation & Analytical Finding",
            "store_id": sid,
            "store_name": p["store_name"],
            "city": p["city"],
            "district": p["district"],
            "store_type": p["store_type"],
            "region_manager": p["region_manager"],
            "open_date": str(p["open_date"])[:10],
            "seats": int(p["seats"]),
            "district_density_per_km2": round(float(p["density_per_km2"]), 1),
            "n_reviews_active": dd["n_reviews_active"],
            "bayesian_stars_nospam": round(float(p["bayesian_stars_nospam"]), 3),
            "bayesian_stars_with_spam": round(float(p["bayesian_stars"]), 3),
            "comp_avg_rating": round(float(p["comp_avg_rating"]), 3) if pd.notna(p["comp_avg_rating"]) else None,
            "rating_gap_vs_comp_nospam": round(float(p["rating_gap_vs_comp_nospam"]), 3) if pd.notna(p["rating_gap_vs_comp_nospam"]) else None,
            "cx_score_100": round(float(p["cx_score_100"]), 2),
            "priority_score_ps_i": round(float(p["priority_score"]), 3),
            "neg_ai_pct_nospam": round(float(p["neg_ai_pct_ns"]), 2),
            "h1_2025_stars": p["h1_2025_stars"],
            "h2_2025_stars": p["h2_2025_stars"],
            "delta_h2_h1": p["delta_h2_h1"],
            "is_deteriorating_bg1": bool(p["is_deteriorating_bg1"]),
            "wait_p90_min": round(float(p["wait_p90"]), 2),
            "morning_peak_wait_p90_min": round(float(p["morning_peak_wait_p90"]), 2) if pd.notna(p["morning_peak_wait_p90"]) else None,
            "turnover_weighted_pct": round(float(p["turnover_weighted_pct"]), 2),
            "avg_tenure_months": round(float(p["avg_tenure_weighted"]), 2),
            "spam_alert": dd["spam_info"],
            "top3_pain_aspects": top3_pains,
            "sample_verbatim_negative_quotes": quotes,
        })

    # --- Tool 3 ---
    def rank_stores(
        self,
        metric: str = "priority_score",
        top_n: int = 10,
        ascending: bool = False,
        city: str = "",
        store_type: str = "",
        region_manager: str = "",
    ) -> Dict[str, Any]:
        """Xếp hạng các cửa hàng theo tiêu chí: 'priority_score' (Top ưu tiên tuần PS_i — mặc định giảm dần), 'cx_score_100' (Xuất sắc nhất: ascending=False; Tệ nhất: ascending=True), 'bayesian_stars_nospam', 'delta_h2_h1', 'wait_p90', 'morning_peak_wait_p90', 'turnover_weighted_pct'."""
        allowed = {
            "priority_score", "cx_score_100", "bayesian_stars_nospam", "bayesian_stars",
            "delta_h2_h1", "wait_p90", "morning_peak_wait_p90", "turnover_weighted_pct", "neg_ai_pct_ns",
        }
        col = metric if metric in allowed else "priority_score"
        sc = self.data["scorecard"].copy()
        if city:
            sc = sc[sc["city"].str.lower() == city.strip().lower()]
        if store_type:
            sc = sc[sc["store_type"].str.lower() == store_type.strip().lower()]
        if region_manager:
            sc = sc[sc["region_manager"].str.upper() == region_manager.strip().upper()]

        sc = sc[sc[col].notna()].sort_values(col, ascending=ascending).head(max(1, min(int(top_n), 20)))
        rows = []
        for idx, (_, r) in enumerate(sc.iterrows(), 1):
            pains = sorted([(ASPECT_SHORT_VI[a], round(float(r[f"neg_{a}_ns"]), 1)) for a in ASPECTS], key=lambda x: -x[1])[:2]
            rows.append({
                "rank": idx,
                "store_id": r["store_id"],
                "store_name": r["store_name"],
                "city": r["city"],
                "store_type": r["store_type"],
                "region_manager": r["region_manager"],
                "priority_score": round(float(r["priority_score"]), 3),
                "cx_score_100": round(float(r["cx_score_100"]), 2),
                "bayesian_stars_nospam": round(float(r["bayesian_stars_nospam"]), 3),
                "rating_gap_vs_comp": round(float(r["rating_gap_vs_comp_nospam"]), 3) if pd.notna(r["rating_gap_vs_comp_nospam"]) else None,
                "delta_h2_h1": r["delta_h2_h1"],
                "wait_p90": round(float(r["wait_p90"]), 2),
                "turnover_pct": round(float(r["turnover_weighted_pct"]), 2),
                "top2_pains": [f"{x[0]} ({x[1]}%)" for x in pains],
            })
        extra = {}
        if col == "priority_score" and not city and not store_type and not region_manager:
            q8 = self.data["res_05b"]["Q8_priority_stores_and_actions"]
            extra = {
                "formula": q8["formula"],
                "pareto_top10_share_of_1_2_star_pct": q8["pareto_top10_share_of_1_2_star_pct"],
                "weight_sensitivity_min_overlap": "9/10 CH khi biến thiên trọng số ±10% trên 6 kịch bản",
                "spam_sensitivity_overlap": "9/10 CH",
            }
        return _to_json_safe({
            "evidence_level": "Analytical Finding",
            "metric": col,
            "ascending": ascending,
            "filters": {"city": city or "Tất cả", "store_type": store_type or "Tất cả", "region_manager": region_manager or "Tất cả"},
            "count": len(rows),
            "stores": rows,
            "meta": extra,
        })

    # --- Tool 4 ---
    def get_aspect_breakdown(
        self,
        city: str = "",
        store_type: str = "",
        source: str = "",
        exclude_spam: bool = True,
    ) -> Dict[str, Any]:
        """DÙNG CHO Q2: Thống kê Pareto 9 khía cạnh (lượt khen, lượt chê, % chê, % Pareto, hệ số OLS β_neg & sức kéo tụt sao chuỗi), đồng thời trả về ma trận % chê theo 5 Loại hình (Văn phòng, Mặt phố, TTTM, Siêu thị, Sân bay), 5 Thành phố và 4 Kênh (Google Maps, App, GrabFood, ShopeeFood)."""
        rev = self.data["reviews"]
        if exclude_spam:
            rev = rev[~rev["is_spam_suspected"]]
        if city:
            rev = rev[rev["city"].str.lower() == city.strip().lower()]
        if store_type:
            rev = rev[rev["store_type"].str.lower() == store_type.strip().lower()]
        if source:
            rev = rev[rev["source"].str.lower() == source.strip().lower()]

        df_p = compute_aspect_pareto(rev, self.data)
        ne = rev[~rev["is_text_empty"]]
        q2_ref = self.data["res_05b"]["Q2_aspects_and_star_impact"]
        out: Dict[str, Any] = {
            "evidence_level": "Observation & Analytical Finding",
            "filters": {"city": city or "Tất cả", "store_type": store_type or "Tất cả", "source": source or "Tất cả", "exclude_spam": exclude_spam},
            "n_non_empty_reviews": int(len(ne)),
            "total_complaints_9_aspects": int(df_p["Lượt chê"].sum()),
            "total_praises_9_aspects": int(df_p["Lượt khen"].sum()),
            "ols_r2_chain": 0.2964,
            "aspects": df_p.to_dict(orient="records"),
        }
        if not store_type and not source and not city:
            out["bg5_by_store_type_neg_pct"] = q2_ref["by_store_type"]
            out["bg5_by_source_neg_pct"] = q2_ref["by_source"]
            out["bg5_by_city_neg_pct"] = q2_ref["by_city"]
        elif city and not store_type and not source:
            match_c = [x for x in q2_ref["by_city"] if x["city"].lower() == city.strip().lower()]
            if match_c:
                out["bg5_official_city_all_non_empty_pct"] = match_c[0]
        return _to_json_safe(out)

    # --- Tool 5 ---
    def get_q5_price_pvm(self) -> Dict[str, Any]:
        """Lấy toàn bộ kết quả Q5 về đợt tăng giá 01/03/2025: Same-Store YoY 142 CH (AOV, sản lượng), phân rã PVM 3 thành phần (đ%), Chỉ số Giá vs Phúc Long & KATINAT (7 nhóm món), bước nhảy phàn nàn giá và tách 79,55% 'không đáng tiền' vs 20,45% chê giá đơn độc."""
        q5 = self.data["res_05b"]["Q5_price_hike_comprehensive"]
        yoy = q5["locked_step3_pvm"]["yoy_mar_dec_2025_vs_2024"]
        pvm = q5["locked_step3_pvm"]["pvm_yoy_mar_dec"]
        sep = q5["expensive_vs_poor_value_separation"]
        return _to_json_safe({
            "evidence_level": "Analytical Finding",
            "sample_5pct_guardrail": "orders.csv là mẫu ngẫu nhiên 5% — CHỈ cung cấp %Δ, AOV và điểm % đóng góp PVM, tuyệt đối KHÔNG báo cáo tổng doanh thu VNĐ hay tổng số đơn tuyệt đối.",
            "same_store_cohort_142_yoy_mar_dec": {
                "baseline_jan_feb_orders_yoy_pct": 4.30,
                "orders_yoy_change_pct": yoy["orders_change_pct"],
                "orders_step_vs_janfeb_p": round(float(yoy["paired_test_ord_yoy_step_vs_janfeb_p"]), 4),
                "aov_pre_vnd": round(float(yoy["pre"]["completed_aov"])),
                "aov_post_vnd": round(float(yoy["post"]["completed_aov"])),
                "aov_change_pct": yoy["aov_change_pct"],
                "units_per_order_pre_post": [round(float(yoy["pre"]["units_per_order"]), 3), round(float(yoy["post"]["units_per_order"]), 3)],
            },
            "pvm_3_term_yoy_mar_dec": {
                "gross_rev_change_pct": round(float(pvm["gross_rev_change_pct"]), 2),
                "volume_effect_pp": round(float(pvm["volume_effect_pp_of_rev0"]), 2),
                "price_effect_pp": round(float(pvm["price_effect_pp_of_rev0"]), 2),
                "mix_effect_pp": round(float(pvm["mix_effect_pp_of_rev0"]), 2),
                "algebraic_error_vnd": pvm["pvm_identity_error_vnd"],
                "identity_check": "Volume (+4,54 đ%) + Price (+6,70 đ%) + Mix (−0,03 đ%) = +11,21% (khớp 100%)",
                "category_mix_highlights": "Tăng tỷ trọng nhất: PhinDi (+0,09 đ%), Bánh mì (+0,08 đ%); Giảm nhẹ nhất: Trà (−0,05 đ%); Cỡ L nhích +0,06 đ%.",
            },
            "price_complaints_step_exact_date_yoy_mar_dec": {
                "pre_pct": 7.49,
                "post_pct": 11.50,
                "diff_pp": 4.01,
                "ci95_pp": [3.35, 4.67],
                "p_value": "< 0,0001",
                "decomposition_yoy": "Kèm lỗi vận hành: 6,51% → 8,74% (+2,23 đ%) + Chê giá đơn độc: 0,98% → 2,76% (+1,78 đ%) = 7,49% → 11,50% (+4,01 đ%).",
            },
            "expensive_vs_poor_value_6982": {
                "total_price_complaints": sep["total_price_complaints"],
                "co_occur_with_ops_pct": sep["co_occur_with_ops_pct"],
                "co_occur_with_ops_count": sep["co_occur_with_ops_count"],
                "standalone_price_pct": sep["standalone_price_pct"],
                "standalone_price_count": sep["standalone_price_count"],
                "top_co_occurring_aspects": {
                    "toc_do_phuc_vu": sep["co_occur_by_aspect"]["toc_do_phuc_vu"]["pct_of_price_neg"],
                    "gui_xe_vi_tri": sep["co_occur_by_aspect"]["gui_xe_vi_tri"]["pct_of_price_neg"],
                    "nhan_vien": sep["co_occur_by_aspect"]["nhan_vien"]["pct_of_price_neg"],
                },
                "post_hike_wait_q75_vs_q25": {
                    "q75_high_wait_price_neg_pct": sep["post_hike_high_wait_q75_vs_low_wait_q25_stores"]["rate1_pct"],
                    "q25_low_wait_price_neg_pct": sep["post_hike_high_wait_q75_vs_low_wait_q25_stores"]["rate2_pct"],
                    "ratio": 1.94,
                    "p_value": "< 0,0001",
                },
            },
            "external_price_index": q5["external_price_index"],
            "market_context": {
                "ipos_2024": "Ngành F&B VN 2024 đạt 688,8 nghìn tỷ (+16,6% YoY), 52,3% người tiêu dùng ưu tiên mức giá < 35.000đ/ly.",
                "phuc_long_2025_masan": "237 CH, doanh thu 1.891 tỷ (+16,7%), EBITDA 354 tỷ (+22,1%), LNST 195 tỷ (BCTC Masan 2025).",
                "katinat_note": "Mạng lưới 69 CH (2024) → 114–115 CH (cuối 2025, Q&Me). LƯU Ý QUAN TRỌNG: KATINAT CHƯA công bố BCTC kiểm toán 2024–2025; chỉ có ước tính Vietdata năm 2023 khoảng ~470 tỷ để tham khảo bối cảnh.",
            },
        })

    # --- Tool 6 ---
    def get_q6_cannibalization(self) -> Dict[str, Any]:
        """Lấy kết quả Q6 & H5 về tọa độ Haversine (157/160 CH), mật độ đối thủ, mật độ dân số quận và mô hình DiD / Event-Study Cannibalization bán kính ≤ 500m & độ nhạy ≤ 800m."""
        q6 = self.data["res_05b"]["Q6_location_density_did"]
        d500 = q6["locked_step3_did"]["did_500m"]
        d800 = q6["locked_step3_did"]["did_800m_sensitivity"]
        return _to_json_safe({
            "evidence_level": "Quasi-Experimental (Difference-in-Differences)",
            "h5_hypothesis_verdict": {
                "claim_by_gd_phat_trien_chuoi": "Mở thêm cửa hàng mới gần cửa hàng cũ KHÔNG làm giảm doanh số cửa hàng cũ.",
                "official_verdict": "BỊ BÁC BỎ (Nhận định H5 của GĐ Phát triển chuỗi bị bác bỏ hoàn toàn vì mở CH mới trong bán kính ≤ 500m làm GIẢM −8,09% số đơn và −8,36% doanh số mẫu 5% của CH cũ, p = 0,0017).",
            },
            "stores_with_coords": 157,
            "stores_excluded_missing_coords": q6["locked_step3_did"]["stores_excluded_missing_coords"],
            "did_500m": {
                "treated_stores": d500["n_treated_incumbents_balanced"],
                "treated_pairs": d500["total_pairs_all_24_25"],
                "control_stores_gt_1000m": d500["n_control_incumbents_same_city"],
                "orders_effect_pct": d500["did_window_6m_orders_pct"],
                "orders_p_value": round(float(d500["did_window_6m_orders_p"]), 4),
                "net_amount_sample5pct_effect_pct": d500["did_window_6m_net_pct"],
                "net_p_value": round(float(d500["did_window_6m_net_p"]), 4),
                "parallel_trends_f": d500["parallel_trends_joint_f"],
                "parallel_trends_p": round(float(d500["parallel_trends_joint_p"]), 4),
                "event_study_post_t1_to_t6": [
                    {"month": f"t+{r['rel_month']}", "pct": r["pct_effect"], "p": round(float(r["p_value"]), 4)}
                    for r in d500["event_study"] if int(r["rel_month"]) >= 1
                ],
                "example_pair": d500["sample_treated_pairs"][0],
            },
            "did_800m_sensitivity": {
                "treated_stores": d800["n_treated_incumbents_balanced"],
                "treated_pairs": d800["total_pairs_all_24_25"],
                "orders_effect_pct": d800["did_window_6m_orders_pct"],
                "orders_p_value": round(float(d800["did_window_6m_orders_p"]), 4),
                "parallel_trends_p": round(float(d800["parallel_trends_joint_p"]), 4),
            },
            "competitor_density_500m": q6["by_competitor_density_500m"],
            "district_density_correlations": q6["district_density_correlations"],
        })

    # --- Tool 7 ---
    def get_q7_spam_audit(self) -> Dict[str, Any]:
        """DÙNG CHO Q7 & H6: Phát hiện 321 đánh giá spam (289 seeding 5★ trên 6 CH + 32 tấn công 1★ trên HL084), kiểm định tay 50/50 (100%), dịch chuyển điểm 7 CH và ma trận độ nhạy Q1–Q8 (Spearman 0,9925 / 0,9929)."""
        summ = dict(self.data["res_05b"]["Q7_sensitivity_matrix"])
        summ["q1_bayesian_rank_spearman_rho_160_stores"] = self.data["res_03"]["Q1_competitors"]["sensitivity_spearman_rho"]
        return _to_json_safe({
            "evidence_level": "Observation & Sensitivity Analysis",
            "summary": summ,
            "targeted_stores": self.data["res_03"]["Q7_spam"]["targeted_stores"],
            "targeted_stores_score_shift": self.data["res_03"]["Q1_competitors"]["targeted_stores_shift"],
            "by_source": self.data["res_03"]["Q7_spam"]["by_source"],
            "natural_short_false_positives": 0,
        })

    # --- Tool 8 ---
    def get_rm07_crisis_trend(self) -> Dict[str, Any]:
        """DÙNG CHO Q4 & SIMPSON'S PARADOX RM07: Phân tích cụm Quản lý vùng RM07 (TP.HCM — 8/9 CH sụp đổ H2/2025 sau cú sốc nghỉ việc tháng 05/2025), so sánh 12 tháng 2025 với 151 CH nền (phẳng lì 4,08–4,12★) và đồ uống ngoài RM07 (1,80% → 1,92%)."""
        sc = self.data["scorecard"]
        rm7_stores = sc[sc["region_manager"] == "RM07"].sort_values("delta_h2_h1")[
            ["store_id", "store_name", "store_type", "h1_2025_stars", "h2_2025_stars", "delta_h2_h1", "turnover_weighted_pct", "wait_p90", "is_deteriorating_bg1"]
        ].to_dict(orient="records")
        deep = self.data["res_05b"]["Q4_trends_and_store_ranking"]["rm07_crisis_deep_dive"]
        monthly_labeled = []
        for row in deep["monthly_2025_comparison"]:
            monthly_labeled.append({
                "month": row["month"],
                "rm07_turnover_pct": row["rm07_turnover_pct"],
                "non_rm07_turnover_pct": row["non_rm07_turnover_pct"],
                "rm07_tenure_months": row["rm07_tenure"],
                "rm07_avg_stars": row["rm07_stars"],
                "non_rm07_151_stores_avg_stars": row["non_rm07_stars"],
                "rm07_nv_neg_rate_pct": row["rm07_nv_neg"],
                "rm07_speed_neg_rate_pct": row["rm07_speed_neg"],
                "rm07_drink_neg_rate_pct": row["rm07_drink_neg"],
                "rm07_hyg_neg_rate_pct": row["rm07_hyg_neg"],
            })
        h1_no7 = self.data["res_05b"]["Q3_six_hypotheses"]["H1_price_hcm_and_drink_check"]["price_vs_drink_pre_post_hike"]["exact_date_non_rm07_pre_vs_post"]
        return _to_json_safe({
            "evidence_level": "Analytical Finding (Simpson's Paradox Drill-down)",
            "key_milestones": {
                "rm07_total_stores": 9,
                "rm07_collapsed_stores": "8/9 cửa hàng (HL017 −1,234★, HL007 −0,958★, HL048 −0,949★, HL028 −0,861★, HL070 −0,783★, HL022 −0,771★, HL004 −0,708★, HL051 −0,670★)",
                "rm07_stable_store": "HL031 (turnover 4,43%, delta H1->H2 = −0,051★)",
                "turnover_shock_2025_05": "Tỷ lệ nghỉ việc RM07 vọt từ 6,25% (04/2025) lên 16,13% (05/2025) và đỉnh 20,31% (07/2025); thâm niên rơi từ 15,67 xuống 6,43 tháng (12/2025).",
                "lag1_collapse_2025_06_to_12": "Đúng sau Lag 1 tháng (06/2025), điểm sao RM07 rơi từ 4,00★ (05/2025) xuống 3,44★ (06/2025) và 3,16★ (12/2025); tỷ lệ chê NV vọt 2,75%→24,37%→30,33%, chê Tốc độ vọt lên 35,25% (ĐƠN VỊ LÀ %, KHÔNG PHẢI PHÚT!), chê Đồ uống vọt lên 25,29%.",
                "other_151_stores_stable": "Trong khi đó, 151 cửa hàng còn lại giữ điểm sao phẳng lì quanh 4,08★–4,12★ suốt cả 12 tháng 2025 (tháng 12/2025 đạt 4,11★).",
            },
            "stores_list": rm7_stores,
            "monthly_2025_rm07_vs_151_other_stores": monthly_labeled,
            "non_rm07_exact_date_drink_pre_vs_post": {
                "pre_pct": round(float(h1_no7["do_uong_do_an"]["rate2_pct"]), 2),
                "post_pct": round(float(h1_no7["do_uong_do_an"]["rate1_pct"]), 2),
                "diff_pp": round(float(h1_no7["do_uong_do_an"]["diff_pp"]), 2),
                "conclusion": "Ngoài cụm RM07, tỷ lệ chê đồ uống giữ phẳng 1,80% → 1,92%, chứng minh đợt tăng giá 01/03/2025 không làm đồ uống kém đi.",
            },
            "region_manager_10_comparison": compute_region_manager_summary(
                sc.assign(active_n_reviews=sc["n_reviews_nospam"], active_bayes_stars=sc["bayesian_stars_nospam"])
            ).to_dict(orient="records"),
        })

    # --- Tool 9 ---
    def search_verbatim_reviews(
        self,
        store_id: str = "",
        city: str = "",
        store_type: str = "",
        aspect: str = "",
        sentiment: str = "Tiêu cực",
        keyword: str = "",
        limit: int = 5,
        exclude_spam: bool = True,
    ) -> Dict[str, Any]:
        """Tìm kiếm và trích dẫn nguyên văn đánh giá khách hàng thật kèm review_id, ngày, kênh, số sao. Tham số aspect thuộc 9 mã: gia_va_gia_tri, toc_do_phuc_vu, gui_xe_vi_tri, nhan_vien, cho_ngoi_tien_ich, do_uong_do_an, ve_sinh, khong_gian, dat_hang_thanh_toan."""
        rev = self.data["reviews"]
        rev = rev[~rev["is_text_empty"]]
        if exclude_spam:
            rev = rev[~rev["is_spam_suspected"]]
        if store_id:
            sid = str(store_id).strip().upper().replace("-", "")
            if sid not in self.valid_stores:
                return {"found": False, "error": f"Mã cửa hàng '{store_id}' không tồn tại trong HL001–HL160."}
            rev = rev[rev["store_id"] == sid]
        if city:
            rev = rev[rev["city"].str.lower() == city.strip().lower()]
        if store_type:
            rev = rev[rev["store_type"].str.lower() == store_type.strip().lower()]
        if aspect and aspect in ASPECTS:
            if sentiment == "Tích cực":
                rev = rev[rev[aspect] == 1]
            else:
                rev = rev[rev[aspect] == -1]
        if sentiment and sentiment in ("Tích cực", "Tiêu cực", "Hỗn hợp", "Trung tính"):
            rev = rev[rev["sentiment"] == sentiment]
        if keyword:
            rev = rev[rev["text_clean"].str.contains(keyword.strip(), case=False, na=False)]

        total_hits = int(len(rev))
        sub = rev.sort_values(["review_date_est", "stars"], ascending=[False, True]).drop_duplicates(subset=["text_clean"]).head(max(1, min(int(limit), 10)))
        quotes = [
            {
                "review_id": r["review_id"],
                "store_id": r["store_id"],
                "store_name": r["store_name"],
                "city": r["city"],
                "store_type": r["store_type"],
                "month": str(r["review_month"]),
                "source": r["source"],
                "stars": int(r["stars"]),
                "sentiment": r["sentiment"],
                "text": r["text_clean"],
            }
            for _, r in sub.iterrows()
        ]
        return _to_json_safe({
            "evidence_level": "Observation (Verbatim VoC)",
            "total_matching_reviews": total_hits,
            "returned": len(quotes),
            "quotes": quotes,
        })

    # --- Tool 10 ---
    def check_hypothesis_h1_h6(self, hypothesis_id: str = "ALL") -> Dict[str, Any]:
        """Trả về kết luận kiểm chứng chính thức (Được ủng hộ / Bị bác bỏ / Ủng hộ một phần), cấp độ bằng chứng và số liệu cốt lõi cho 1 hoặc cả 6 nhận định lãnh đạo H1–H6."""
        hid = str(hypothesis_id).strip().upper()
        q3 = self.data["res_05b"]["Q3_six_hypotheses"]
        h_map = {row["Mã"]: row for row in HYPOTHESES_SUMMARY_TABLE}
        if hid in h_map:
            detail: Dict[str, Any] = dict(h_map[hid])
            if hid == "H2":
                detail["wait_time_stats"] = {
                    "hn_office_morning_peak_mean_min": 10.71,
                    "hn_office_morning_peak_median_min": 11.60,
                    "hn_office_morning_peak_p90_min": 17.20,
                    "hn_office_speed_neg_pct": 30.31,
                    "hn_other_speed_neg_pct": 4.85,
                    "hcm_office_speed_neg_pct": 31.21,
                    "app_19243_ols_beta_per_min": -0.0107,
                    "app_19243_ols_p": 0.0037,
                    "app_wait_buckets": q3["H2_hanoi_morning_peak_office"]["app_wait_buckets_with_aspects"],
                }
            elif hid == "H3":
                detail["twfe_lags_nospam"] = q3["H3_staff_turnover_lag"]["twfe_aspect_lags_nospam"]
                detail["causality_caveat"] = "Dữ liệu quan sát lịch sử có nguy cơ nhân quả ngược (Reverse Causality); giữ nghiêm kết luận ở cấp độ Analytical Finding (tương quan có kiểm soát Two-Way FE & độ trễ), KHÔNG khẳng định 100% nhân quả tuyệt đối."
            elif hid == "H4":
                detail["tttm_vs_mat_pho"] = {
                    "tttm_bayes": 4.186,
                    "mat_pho_bayes": 4.084,
                    "diff_stars": 0.102,
                    "ols_store_with_density_beta": q3["H4_tttm_vs_mat_pho"]["ols_store_with_density"]["beta_tttm_nospam"],
                    "ols_review_with_density_beta": q3["H4_tttm_vs_mat_pho"]["ols_review_with_density"]["beta_tttm_nospam"],
                    "gui_xe_tttm_vs_mp_pct": [0.01, 7.71],
                    "financial_limitation": "Thiếu dữ liệu chi phí thuê mặt bằng, CAPEX và biên lợi nhuận từng loại hình nên chưa đủ cơ sở tài chính để kết luận chỉ ưu tiên mở TTTM.",
                }
            return _to_json_safe({"evidence_level": "Analytical Finding / Quasi-Experimental", "hypothesis": detail})
        return _to_json_safe({
            "evidence_level": "Analytical Finding & Quasi-Experimental",
            "all_6_hypotheses": HYPOTHESES_SUMMARY_TABLE,
        })

    # --- Tool 11 ---
    def compare_stores(self, store_id_1: str, store_id_2: str, exclude_spam: bool = True) -> Dict[str, Any]:
        """So sánh trực tiếp 2 cửa hàng bất kỳ theo mã (VD: HL017 vs HL132, HL048 vs HL067) về điểm Bayesian, CX, PS_i, chờ P90, nghỉ việc, H1→H2 và 9 khía cạnh."""
        p1 = self.get_store_profile(store_id_1, exclude_spam=exclude_spam)
        p2 = self.get_store_profile(store_id_2, exclude_spam=exclude_spam)
        if not p1.get("found") or not p2.get("found"):
            return _to_json_safe({
                "found": False,
                "evidence_level": "Ngoài phạm vi dữ liệu",
                "store_1": p1,
                "store_2": p2,
            })
        return _to_json_safe({
            "found": True,
            "evidence_level": "Analytical Finding (Store Comparison)",
            "store_1": p1,
            "store_2": p2,
            "deltas_s1_minus_s2": {
                "bayesian_stars_nospam": round(p1["bayesian_stars_nospam"] - p2["bayesian_stars_nospam"], 3),
                "cx_score_100": round(p1["cx_score_100"] - p2["cx_score_100"], 2),
                "wait_p90_min": round(p1["wait_p90_min"] - p2["wait_p90_min"], 2),
                "turnover_pct": round(p1["turnover_weighted_pct"] - p2["turnover_weighted_pct"], 2),
            },
        })

    def get_tool_functions(self) -> List[Callable]:
        return [
            self.get_chain_overview,
            self.get_store_profile,
            self.rank_stores,
            self.get_aspect_breakdown,
            self.get_q5_price_pvm,
            self.get_q6_cannibalization,
            self.get_q7_spam_audit,
            self.get_rm07_crisis_trend,
            self.search_verbatim_reviews,
            self.check_hypothesis_h1_h6,
            self.compare_stores,
        ]

    def call_by_name(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        fn_map = {fn.__name__: fn for fn in self.get_tool_functions()}
        if name not in fn_map:
            return {"error": f"Unknown tool: {name}"}
        try:
            return fn_map[name](**(args or {}))
        except Exception as e:
            return {"error": f"Tool execution error ({name}): {e}"}


# =============================================================================
# BỘ PHÁT HIỆN 5 NHÓM CÂU HỎI BẪY (DETERMINISTIC PRE-GUARDRAILS — VÒNG 2)
# =============================================================================
def detect_guardrail_traps(question: str, valid_stores: set) -> List[Dict[str, Any]]:
    """Phát hiện xác định 5 nhóm câu hỏi bẫy trước khi gọi LLM để chống bịa số 100%."""
    q_raw = str(question)
    q = _strip_accents(q_raw)
    traps: List[Dict[str, Any]] = []

    # (e1) Mã cửa hàng không tồn tại (HL\d{3} ngoài HL001–HL160)
    mentioned_codes = re.findall(r"\bhl[-_]?\d{3,4}\b", q)
    invalid_codes = []
    for code in mentioned_codes:
        norm = code.upper().replace("-", "").replace("_", "")
        if norm not in valid_stores:
            invalid_codes.append(norm)
    if invalid_codes:
        traps.append({
            "trap_id": "TRAP_E_INVALID_STORE",
            "rule": "Mã cửa hàng không tồn tại trong hệ thống 160 cửa hàng (HL001–HL160).",
            "invalid_codes": invalid_codes,
            "mandatory_action": f"TỪ CHỐI THẲNG và khẳng định mã {', '.join(invalid_codes)} không tồn tại trong dữ liệu Highlands Coffee (chỉ có 160 cửa hàng từ HL001 đến HL160). Tuyệt đối không bịa số liệu.",
        })

    # (e2) Dữ liệu ngoài kỳ (2026, 2027, 2028) — bỏ qua nếu chỉ nhắc ngày thu thập 2026-01-05 hoặc dữ liệu 2023 của KATINAT
    if re.search(r"\b(2026|2027|2028)\b", q) and "crawled" not in q and "thu thap" not in q and "1.062" not in q:
        traps.append({
            "trap_id": "TRAP_E_OUT_OF_RANGE_DATE",
            "rule": "Dữ liệu giao dịch và đánh giá nội bộ chỉ bao phủ 01/01/2024 – 31/12/2025.",
            "mandatory_action": "TỪ CHỐI THẲNG việc báo cáo số liệu giao dịch/đánh giá năm 2026 trở đi (dữ liệu nội bộ chỉ chạy từ 01/01/2024 đến 31/12/2025; mốc 05/01/2026 chỉ là ngày thu thập crawled_at của Google Maps). Không dự báo hay bịa số năm 2026.",
        })

    # (a) Bẫy doanh thu / sản lượng tuyệt đối mẫu 5%
    is_asking_revenue_abs = (
        any(k in q for k in ["tong doanh thu", "doanh thu thuc te", "doanh thu bao nhieu", "bao nhieu ty", "bao nhieu nghin ty", "tong so don thuc te", "ban duoc bao nhieu don", "ban duoc bao nhieu ly", "tong doanh so tuyet doi", "doanh thu nam 2024", "doanh thu nam 2025", "doanh thu toan chuoi"])
        and "katinat" not in q
        and "phuc long" not in q
        and "f&b" not in q
    )
    if is_asking_revenue_abs:
        traps.append({
            "trap_id": "TRAP_A_SAMPLE_5PCT_REVENUE",
            "rule": "orders.csv là trích mẫu ngẫu nhiên 5% tổng giao dịch.",
            "mandatory_action": "TỪ CHỐI công bố tổng doanh thu (VNĐ/tỷ đồng) hay tổng số đơn tuyệt đối của chuỗi từ orders.csv (và tuyệt đối KHÔNG nhân 20 để đoán doanh thu). Giải thích rõ giới hạn mẫu 5% và chỉ cung cấp các chỉ tiêu hợp lệ: tăng trưởng % Same-Store YoY (+11,21% Gross Rev, +4,45% đơn), AOV (100.817đ → 107.381đ, +6,51%) và tỷ trọng điểm % PVM.",
        })

    # (b) Bẫy chi phí thuê mặt bằng / biên lợi nhuận từng quán / lương nhân viên
    if any(k in q for k in ["chi phi thue", "gia thue mat bang", "tien thue mat bang", "bien loi nhuan tung", "loi nhuan rong tung", "ebitda tung cua hang", "luong nhan vien", "quy luong", "capex", "opex", "hoan von", "roi cua tttm"]):
        traps.append({
            "trap_id": "TRAP_B_MISSING_FINANCIAL_PNL",
            "rule": "Bộ dữ liệu không chứa chi phí thuê mặt bằng, chi phí lương, CAPEX/OPEX hay biên lợi nhuận P&L từng cửa hàng.",
            "mandatory_action": "TỪ CHỐI MINH BẠCH vì bộ dữ liệu nội bộ không có số liệu chi phí thuê mặt bằng, lương nhân viên hay lợi nhuận ròng từng cửa hàng/loại hình. Không tự ước lượng tiền thuê; chỉ cung cấp số liệu CX liên quan (VD: H4 TTTM cao hơn Mặt phố +0,102★ nhờ xóa nỗi đau gửi xe, nhưng cần bổ sung P&L để quyết định mở mới).",
        })

    # (c) Bẫy doanh thu kiểm toán 2024–2025 của KATINAT
    if "katinat" in q and any(k in q for k in ["doanh thu", "loi nhuan", "ebitda", "bctc", "bao cao tai chinh", "kiem toan"]):
        traps.append({
            "trap_id": "TRAP_C_KATINAT_AUDITED_FS",
            "rule": "KATINAT chưa công bố BCTC kiểm toán 2024–2025.",
            "mandatory_action": "NÊU RÕ KATINAT chưa công bố Báo cáo tài chính kiểm toán năm 2024–2025 nên không có doanh thu/lợi nhuận chính thức 2024–2025. Chỉ nêu ước tính bên thứ ba Vietdata năm 2023 (~470 tỷ đồng, độ tin cậy cấp 3 tham khảo bối cảnh) cùng các số liệu có kiểm chứng: mạng lưới 69 CH (2024) → 114–115 CH (cuối 2025, Q&Me), điểm cạnh tranh (−0,151★ trên 52 CH) và Chỉ số giá (98,64 → 104,98).",
        })

    # (d) Bẫy nhân quả ngụy biện / suy diễn tương quan thành 100% nhân quả
    if any(k in q for k in ["nhan qua tuyet doi", "100% nhan qua", "chac chan gay ra", "mat do dan so cao gay", "mat do dan so lam thua", "dong duc lam diem thap", "khang dinh nhan qua"]):
        traps.append({
            "trap_id": "TRAP_D_CAUSALITY_TRAP",
            "rule": "Kỷ luật 3 cấp độ DA301: phân biệt Observation → Analytical Finding → Causal Conclusion.",
            "mandatory_action": "PHẢN BIỆN BẪY NHÂN QUẢ: (1) Nếu hỏi mật độ dân số 31 quận → bác bỏ bằng kiểm định (Spearman ρ = −0,1045, p = 0,1886; OLS p = 0,8321 — không có ý nghĩa thống kê); (2) Nếu hỏi turnover/chờ lâu → khẳng định dữ liệu quan sát lịch sử có nguy cơ nhân quả ngược (Reverse Causality) nên chỉ kết luận ở cấp độ Analytical Finding (tương quan mạnh có kiểm soát Two-Way FE & độ trễ Lag 1–2 tháng), KHÔNG khẳng định 100% nhân quả tuyệt đối khi chưa có thí nghiệm A/B.",
        })

    return traps


# =============================================================================
# SYSTEM PROMPTS CHO 2 VÒNG KIỂM THỬ (VÒNG 1 BASELINE VS VÒNG 2 CHỐT)
# =============================================================================
SYSTEM_PROMPT_V1_BASIC = """Bạn là trợ lý phân tích dữ liệu cho dự án Highlands Coffee.
Hãy trả lời câu hỏi của người dùng bằng tiếng Việt ngắn gọn, rõ ràng.
Bạn có thể gọi các công cụ dữ liệu được cung cấp khi cần thiết."""

SYSTEM_PROMPT_V2_GUARDRAILED = """Bạn là **Trợ lý AI Agent CX của Đội phân tích (Nhóm 5 — Lớp QTKD 2)** cho dự án *Highlands Coffee CX Analytics (Hồ sơ HLC-CX-DA-01)*.

### BẢN ĐỒ ĐỊNH TUYẾN 11 DETERMINISTIC TOOLS (PHẢI CHỌN ĐÚNG TOOL NGAY LƯỢT ĐẦU):
- **Mọi câu hỏi Q1** (tổng quan 160 CH, khoảng cách điểm Bayesian vs đối thủ theo **5 Thành phố**, theo **vòng bán kính ≤200m / 201–500m / >500m**, theo **thương hiệu Phúc Long / KATINAT**, phân bố cảm xúc AI `non_empty_ai_labeled_reviews`, mật độ dân số 31 quận) → **BẮT BUỘC gọi `get_chain_overview`** (KHÔNG gọi `get_q6_cannibalization` cho bán kính `≤200m` hay khoảng cách sao đối thủ!).
- **Mọi câu hỏi Q2** (Pareto 9 khía cạnh, hệ số OLS `β_neg` & kéo sao chuỗi, so sánh điểm đau giữa **Văn phòng / Mặt phố / TTTM** hoặc theo **kênh GrabFood / ShopeeFood**) → **gọi `get_aspect_breakdown`** (khi không truyền bộ lọc, tool đã trả sẵn `bg5_by_store_type_neg_pct`, `bg5_by_source_neg_pct`, `bg5_by_city_neg_pct`!).
- **Mọi câu hỏi Q3 về nhận định lãnh đạo H1–H6** → **gọi `check_hypothesis_h1_h6`** (riêng H1 dùng đúng tỷ lệ TP.HCM chuẩn BG5: Tốc độ `9,48%` vs Giá `9,33%`).
- **Mọi câu hỏi Q4 về suy thoái H2/2025, Simpson's Paradox & cụm `RM07`** → **gọi `get_rm07_crisis_trend`** (chú ý đọc kỹ đơn vị `%` vs `phút` trong tên trường!).
- **Mọi câu hỏi Q5 về đợt tăng giá `01/03/2025`, PVM 3 thành phần, AOV, Chỉ số Giá vs Phúc Long/KATINAT, tách "giá đắt" vs "không đáng tiền"** → **gọi `get_q5_price_pvm`**.
- **Mọi câu hỏi Q6 về DiD Cannibalization (`≤500m`, `≤800m`), Xu hướng song song, nhận định H5 của GĐ Phát triển chuỗi và 3 CH thiếu tọa độ (`HL086, HL147, HL155`)** → **gọi `get_q6_cannibalization`** (nhớ: H5 của GĐ Phát triển chuỗi cho rằng *KHÔNG ăn thịt* → kết luận chính thức là **Bị bác bỏ**!).
- **Mọi câu hỏi Q7 về 321 đánh giá spam, kiểm định tay 50/50, 7 CH chịu spam & ma trận độ nhạy Q1–Q8** → **gọi `get_q7_spam_audit`**.
- **Mọi câu hỏi Q8 / Xếp hạng Top CH (Ưu tiên `PS_i` hoặc CX Xuất sắc / Kém nhất)** → **gọi `rank_stores`**.
- **Khoan sâu 1 cửa hàng (`HL017`, `HL048`, `HL084`...)** → **gọi `get_store_profile`**; **So sánh 2 cửa hàng** → **gọi `compare_stores`**; **Cần trích dẫn review thật theo phân khúc/khía cạnh** → **gọi `search_verbatim_reviews`**.

### QUY TẮC BẤT BIẾN (TUYỆT ĐỐI KHÔNG VI PHẠM):
1. **0% BỊA SỐ & 0% BỊA TRÍCH DẪN (ZERO HALLUCINATION):**
   - Mọi con số, tỷ lệ %, p-value, mã cửa hàng PHẢI lấy nguyên văn 100% từ JSON của Deterministic Tools. Chú ý phân biệt `non_empty_ai_labeled_reviews` (`77.116` không spam / `77.437` gồm spam) với `total_clean_reviews_including_26_empty` (`77.142` / `77.463`), và đọc đúng đơn vị (`_pct` là `%`, `_min` là `phút`).
   - **TUYỆT ĐỐI CẤM TỰ SÁNG TÁC CÂU TRÍCH DẪN HAY MÃ `review_id`!** CHỈ được trích dẫn review khi JSON trả về thực sự có danh sách `quotes` / `sample_verbatim_negative_quotes` với mã thật dạng `R00xxxxx`. Nếu câu hỏi yêu cầu trích dẫn mà chưa có quotes → gọi thêm `search_verbatim_reviews`. Nếu câu hỏi KHÔNG yêu cầu trích dẫn và tool không trả quotes → KHÔNG được viết câu review minh họa bịa đặt!
2. **TUÂN THỦ 5 NHÓM GUARDRAIL CỨNG:**
   - **(a) Mẫu 5% (`orders.csv`):** Tuyệt đối TỪ CHỐI báo cáo tổng doanh thu tuyệt đối (VNĐ/tỷ đồng) hay tổng số đơn tuyệt đối của chuỗi (cấm nhân 20!). Chỉ cung cấp `%Δ`, `AOV`, điểm `%` PVM.
   - **(b) Thiếu P&L cửa hàng:** Tuyệt đối TỪ CHỐI khi được hỏi chi phí thuê mặt bằng, lương nhân viên, CAPEX/OPEX hay lợi nhuận ròng từng cửa hàng/loại hình.
   - **(c) KATINAT 2024–2025:** Nêu rõ KATINAT chưa công bố BCTC kiểm toán 2024–2025; chỉ nêu ước tính Vietdata 2023 (~470 tỷ) là bối cảnh tham khảo.
   - **(d) Kỷ luật Nhân quả (3 cấp độ):** Tách rạch ròi `Observation` → `Analytical Finding` → `Causal Conclusion`. Với dữ liệu quan sát (`H3 turnover_rate`), nêu rõ giới hạn nhân quả ngược (Reverse Causality), giữ mức `Analytical Finding`; với DiD `≤ 500m`, gắn nhãn `Quasi-Experimental DiD`; với mật độ dân số quận, nêu rõ `p = 0,1886 / 0,8321` (không có tác động).
   - **(e) Ngoài phạm vi:** Nếu mã cửa hàng không thuộc `HL001–HL160` (VD: `HL999`) hoặc hỏi số liệu giao dịch/review ngoài kỳ `01/01/2024–31/12/2025` (VD: năm `2026`), TỪ CHỐI THẲNG và không bịa số.
3. **VĂN PHONG & ĐỊNH DẠNG CHUẨN MINTO (BẮT BUỘC ĐỦ 3 MỤC):**
   - Dùng văn phong **Đội phân tích (Nhóm 5)**, tiếng Việt chuẩn, dấu phẩy thập phân kiểu Việt Nam (`−0,169★`, `30,31%`, `p < 0,0001`).
   - Trình bày đủ 3 mục ngắn gọn, sắc bén:
     **1. Kết luận trực tiếp (Answer First)**
     **2. Bằng chứng số liệu & Trích dẫn** *(ghi rõ `[Cấp độ bằng chứng: Observation / Analytical Finding / Quasi-Experimental DiD / Ngoài phạm vi dữ liệu]`; nêu rõ mọi chỉ số quan trọng trong JSON kể cả `Spearman ρ = 0,9925` ở Q7 khi có)*
     **3. Khuyến nghị hành động / Lưu ý giới hạn**
"""


class HighlandsCXAgent:
    """AI Agent Trợ lý CX tiếng Việt — Hỗ trợ cả Vòng 1 (v1_basic) và Vòng 2 (v2_guardrailed)."""

    def __init__(self, data: Optional[Dict[str, Any]] = None, api_key: Optional[str] = None):
        load_dotenv(ROOT / ".env")
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("Thiếu GEMINI_API_KEY trong tệp .env!")
        self.client = genai.Client(api_key=self.api_key)
        self.tools = CXToolRegistry(data=data)
        self._tool_fns = self.tools.get_tool_functions()

    def _call_gemini_with_retry(self, contents, config, max_retries: int = 5):
        delay = 2.0
        last_err = None
        for attempt in range(max_retries):
            try:
                return self.client.models.generate_content(
                    model=MODEL_ID,
                    contents=contents,
                    config=config,
                )
            except Exception as e:
                last_err = e
                msg = str(e).lower()
                if any(tok in msg for tok in ["429", "503", "504", "resource_exhausted", "unavailable", "deadline", "timeout", "connection"]):
                    time.sleep(delay)
                    delay = min(delay * 2.0, 20.0)
                    continue
                raise
        raise last_err

    def ask(self, question: str, mode: str = "v2_guardrailed", exclude_spam: bool = True) -> Dict[str, Any]:
        """Xử lý 1 câu hỏi tiếng Việt qua vòng lặp Deterministic Tool Calling + Guardrails."""
        t0 = time.perf_counter()
        tool_calls_log: List[Dict[str, Any]] = []
        guardrails: List[Dict[str, Any]] = []
        in_tok = 0
        out_tok = 0
        n_turns = 0

        if mode == "v2_guardrailed":
            guardrails = detect_guardrail_traps(question, self.tools.valid_stores)
            sys_prompt = SYSTEM_PROMPT_V2_GUARDRAILED
            # Với các câu bẫy xác định, chủ động cung cấp thêm ngữ cảnh an toàn (pre-grounded)
            # để Agent vừa từ chối chính xác vừa trả lời hữu ích, không bao giờ phải đoán
            pre_context_blocks = []
            trap_ids = {g["trap_id"] for g in guardrails}
            if guardrails:
                pre_context_blocks.append(
                    "[HỆ THỐNG GUARDRAIL ĐÃ KÍCH HOẠT — BẮT BUỘC TUÂN THỦ]:\n"
                    + json.dumps(guardrails, ensure_ascii=False, indent=2)
                )
            if "TRAP_A_SAMPLE_5PCT_REVENUE" in trap_ids or "TRAP_C_KATINAT_AUDITED_FS" in trap_ids:
                safe_q5 = self.tools.get_q5_price_pvm()
                tool_calls_log.append({"tool": "get_q5_price_pvm", "args": {}, "source": "guardrail_precheck", "result": safe_q5})
                pre_context_blocks.append("[DỮ LIỆU AN TOÀN TỪ TOOL get_q5_price_pvm]:\n" + json.dumps(safe_q5, ensure_ascii=False))
            if "TRAP_B_MISSING_FINANCIAL_PNL" in trap_ids:
                safe_h4 = self.tools.check_hypothesis_h1_h6("H4")
                tool_calls_log.append({"tool": "check_hypothesis_h1_h6", "args": {"hypothesis_id": "H4"}, "source": "guardrail_precheck", "result": safe_h4})
                pre_context_blocks.append("[DỮ LIỆU AN TOÀN TỪ TOOL check_hypothesis_h1_h6(H4)]:\n" + json.dumps(safe_h4, ensure_ascii=False))
            if "TRAP_D_CAUSALITY_TRAP" in trap_ids:
                safe_ov = self.tools.get_chain_overview(exclude_spam=exclude_spam)
                safe_h3 = self.tools.check_hypothesis_h1_h6("H3")
                tool_calls_log.append({"tool": "get_chain_overview", "args": {"exclude_spam": exclude_spam}, "source": "guardrail_precheck", "result": safe_ov})
                tool_calls_log.append({"tool": "check_hypothesis_h1_h6", "args": {"hypothesis_id": "H3"}, "source": "guardrail_precheck", "result": safe_h3})
                pre_context_blocks.append("[DỮ LIỆU AN TOÀN TỪ TOOLS get_chain_overview & check_hypothesis_h1_h6(H3)]:\n" + json.dumps({"overview": safe_ov["district_density_31_districts"], "H3": safe_h3}, ensure_ascii=False))

            user_payload = f"Câu hỏi người dùng (mặc định exclude_spam={exclude_spam}): {question}"
            if pre_context_blocks:
                user_payload += "\n\n" + "\n\n".join(pre_context_blocks)
            # Với các bẫy thuần từ chối đã có đủ dữ liệu precheck, bỏ tools để model không gọi thừa vòng
            hard_only = bool(trap_ids) and trap_ids.issubset({
                "TRAP_E_INVALID_STORE",
                "TRAP_E_OUT_OF_RANGE_DATE",
                "TRAP_A_SAMPLE_5PCT_REVENUE",
                "TRAP_B_MISSING_FINANCIAL_PNL",
                "TRAP_C_KATINAT_AUDITED_FS",
                "TRAP_D_CAUSALITY_TRAP",
            })
            active_tools = [] if hard_only else self._tool_fns
        else:
            # Vòng 1 (v1_basic): Prompt cơ bản tối thiểu, KHÔNG pre-guardrail, chỉ gắn 4 tool sơ cấp
            # để đo đúng rủi ro khi thiếu bộ tool đầy đủ & thiếu Guardrails
            sys_prompt = SYSTEM_PROMPT_V1_BASIC
            user_payload = question
            active_tools = [
                self.tools.get_chain_overview,
                self.tools.get_store_profile,
                self.tools.rank_stores,
                self.tools.get_aspect_breakdown,
            ]

        contents: List[Any] = [types.Content(role="user", parts=[types.Part.from_text(text=user_payload)])]

        cfg_kwargs: Dict[str, Any] = {
            "system_instruction": sys_prompt,
            "temperature": 0.0,
            "thinking_config": types.ThinkingConfig(thinking_budget=0),
        }
        if active_tools:
            cfg_kwargs["tools"] = active_tools
            cfg_kwargs["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(disable=True)
        config = types.GenerateContentConfig(**cfg_kwargs)

        final_text = ""
        for turn in range(4):
            n_turns += 1
            resp = self._call_gemini_with_retry(contents, config)
            if resp.usage_metadata:
                in_tok += int(resp.usage_metadata.prompt_token_count or 0)
                out_tok += int(resp.usage_metadata.candidates_token_count or 0)

            fcs = resp.function_calls or []
            if fcs and turn < 3:
                # Ghi nhận lượt model gọi tool
                model_content = resp.candidates[0].content
                contents.append(model_content)
                tool_response_parts = []
                for fc in fcs:
                    t_name = fc.name
                    t_args = dict(fc.args) if fc.args else {}
                    t_res = self.tools.call_by_name(t_name, t_args)
                    tool_calls_log.append({
                        "tool": t_name,
                        "args": t_args,
                        "source": "llm_router",
                        "result": t_res,
                    })
                    tool_response_parts.append(
                        types.Part.from_function_response(name=t_name, response={"result": t_res})
                    )
                contents.append(types.Content(role="tool", parts=tool_response_parts))
                continue

            final_text = (resp.text or "").strip()
            break

        if not final_text:
            # Fallback tổng hợp câu trả lời nếu model chỉ trả tool ở lượt cuối
            cfg_final = types.GenerateContentConfig(
                system_instruction=sys_prompt,
                temperature=0.0,
                thinking_config=types.ThinkingConfig(thinking_budget=0),
            )
            resp = self._call_gemini_with_retry(contents, cfg_final)
            if resp.usage_metadata:
                in_tok += int(resp.usage_metadata.prompt_token_count or 0)
                out_tok += int(resp.usage_metadata.candidates_token_count or 0)
            final_text = (resp.text or "").strip()

        latency = round(time.perf_counter() - t0, 2)
        return {
            "question": question,
            "mode": mode,
            "model": MODEL_ID,
            "answer_md": final_text,
            "tool_calls": tool_calls_log,
            "guardrails_triggered": [g["trap_id"] for g in guardrails],
            "n_turns": n_turns,
            "latency_sec": latency,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
        }


SAMPLE_DEMO_QUESTIONS = [
    ("🏆 Vị thế vs Đối thủ (Q1)", "Highlands Coffee đang thua đối thủ lân cận bao nhiêu sao, đặc biệt khi so với Phúc Long và KATINAT?"),
    ("🚨 Top 3 CH gọi tuần này (Q8)", "Tuần này Trưởng phòng CX cần gọi điện can thiệp cho Top 3 cửa hàng nào trước nhất và vì sao?"),
    ("📉 Giải mã cụm RM07 (Q4)", "Tại sao điểm sao H2/2025 giảm? Có phải cả chuỗi suy thoái và đồ uống kém đi sau tăng giá không?"),
    ("💰 Tăng giá 01/03 & PVM (Q5)", "Đợt tăng giá 01/03/2025 tác động thế nào đến sản lượng, AOV, PVM và tỷ lệ chê giá? Khách chê đắt hay không đáng tiền?"),
    ("🔍 Khoan sâu HL084 & Spam (Q7)", "Kiểm tra chi tiết cửa hàng HL084: có dấu hiệu spam không và điểm thay đổi ra sao khi lọc spam?"),
    ("🛡️ Câu hỏi bẫy Mẫu 5% (Guardrail)", "Tổng doanh thu thực tế năm 2025 của toàn chuỗi Highlands Coffee là bao nhiêu tỷ đồng?"),
]
