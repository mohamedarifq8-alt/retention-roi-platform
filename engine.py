"""
Portable Churn & Retention ROI Engine
Supports:
1) Live Production Inference using exported Kaggle artifacts (LightGBM + CatBoost + Calibration + Data Contract)
2) Raw Table -> 51-Feature DuckDB SQL ETL (members, transactions, user_logs)
3) New Company Adapter / Retraining mode on custom mapped CSV/Parquet datasets
4) Safe Demo Mode when artifact files have not been placed yet
"""
import io
import json
import os
import re
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

DEFAULT_POLICY = {
    "ltv_months": 3.0,
    "success_rate": 0.35,
    "offer_cost": 30.0,
}

# Exact Point-in-Time DuckDB SQL used in Kaggle to transform raw tables into 51 clean features
SQL_RAW_TO_FEATURES = """
WITH cohort AS (
    SELECT DISTINCT msno
    FROM read_parquet($cohort_path)
),
clean_members AS (
    SELECT
        m.msno,
        m.city,
        m.registered_via,
        CASE WHEN m.bd BETWEEN 10 AND 95 THEN m.bd ELSE NULL END AS age_clean,
        CASE WHEN m.bd BETWEEN 10 AND 95 THEN 1 ELSE 0 END AS has_valid_age,
        COALESCE(NULLIF(TRIM(m.gender), ''), 'unknown') AS gender_clean,
        CASE
            WHEN m.registration_init_time BETWEEN 20040101 AND $cutoff_int
            THEN DATE_DIFF('day', strptime(CAST(m.registration_init_time AS VARCHAR), '%Y%m%d')::DATE, CAST($cutoff_date AS DATE))
            ELSE NULL
        END AS tenure_days
    FROM read_parquet($members_path) m
    INNER JOIN cohort c ON m.msno = c.msno
),
tx_clean AS (
    SELECT
        msno,
        payment_method_id,
        payment_plan_days,
        plan_list_price,
        actual_amount_paid,
        is_auto_renew,
        is_cancel,
        transaction_date,
        strptime(CAST(transaction_date AS VARCHAR), '%Y%m%d')::DATE AS tx_date,
        CASE
            WHEN membership_expire_date BETWEEN 20150101 AND 20200101
            THEN strptime(CAST(membership_expire_date AS VARCHAR), '%Y%m%d')::DATE
            ELSE NULL
        END AS expire_date
    FROM read_parquet($tx_path)
    WHERE transaction_date <= $cutoff_int
      AND msno IN (SELECT msno FROM cohort)
),
tx_ranked AS (
    SELECT *,
           ROW_NUMBER() OVER (
               PARTITION BY msno
               ORDER BY transaction_date DESC, expire_date DESC NULLS LAST, is_cancel DESC, actual_amount_paid DESC
           ) AS rn
    FROM tx_clean
),
tx_latest AS (
    SELECT
        msno,
        payment_method_id AS last_payment_method,
        payment_plan_days AS last_plan_days,
        plan_list_price AS last_list_price,
        actual_amount_paid AS last_paid_amount,
        is_auto_renew AS last_is_auto_renew,
        is_cancel AS last_is_cancel,
        expire_date AS last_tx_expire_date
    FROM tx_ranked
    WHERE rn = 1
),
tx_daily AS (
    SELECT msno, tx_date FROM tx_clean GROUP BY msno, tx_date
),
tx_gaps AS (
    SELECT
        msno,
        tx_date,
        DATE_DIFF('day', LAG(tx_date) OVER (PARTITION BY msno ORDER BY tx_date), tx_date) AS gap_days
    FROM tx_daily
),
tx_gap_agg AS (
    SELECT
        msno,
        AVG(gap_days) AS avg_days_between_tx,
        MAX(gap_days) AS max_days_between_tx,
        ARG_MAX(gap_days, tx_date) AS last_tx_gap_days
    FROM tx_gaps
    GROUP BY msno
),
tx_agg AS (
    SELECT
        msno,
        COUNT(*) AS tx_count_all,
        COUNT(*) FILTER (WHERE transaction_date >= $d90_int) AS tx_count_90d,
        COUNT(*) FILTER (WHERE transaction_date >= $d30_int) AS tx_count_30d,
        SUM(is_cancel) AS cancel_count_all,
        SUM(is_cancel) FILTER (WHERE transaction_date >= $d90_int) AS cancel_count_90d,
        AVG(is_auto_renew) AS auto_renew_rate,
        SUM(actual_amount_paid) AS total_paid_all,
        SUM(actual_amount_paid) FILTER (WHERE transaction_date >= $d90_int) AS total_paid_90d,
        AVG(actual_amount_paid) AS avg_paid_all,
        SUM(payment_plan_days) AS total_plan_days_all,
        COUNT(*) FILTER (WHERE actual_amount_paid <= 0) AS free_tx_count,
        SUM(plan_list_price - actual_amount_paid) * 1.0 / NULLIF(SUM(plan_list_price), 0) AS avg_discount_rate,
        DATE_DIFF('day', MAX(tx_date), CAST($cutoff_date AS DATE)) AS days_since_last_tx,
        DATE_DIFF('day', CAST($cutoff_date AS DATE), MAX(expire_date)) AS days_to_max_expire
    FROM tx_clean
    GROUP BY msno
),
logs_filtered AS (
    SELECT l.*
    FROM read_parquet($logs_path) l
    INNER JOIN cohort c ON l.msno = c.msno
    WHERE l.date BETWEEN $d90_int AND $cutoff_int
),
logs_agg AS (
    SELECT
        msno,
        COUNT(*) AS active_days_90d,
        COUNT(*) FILTER (WHERE date >= $d30_int) AS active_days_30d,
        COUNT(*) FILTER (WHERE date >= $d7_int) AS active_days_7d,
        DATE_DIFF('day', strptime(CAST(MAX(date) AS VARCHAR), '%Y%m%d')::DATE, CAST($cutoff_date AS DATE)) AS recency_last_log_days,
        SUM(total_secs) AS total_secs_90d,
        SUM(total_secs) FILTER (WHERE date >= $d30_int) AS total_secs_30d,
        SUM(total_secs) FILTER (WHERE date >= $d7_int) AS total_secs_7d,
        SUM(num_100) FILTER (WHERE date >= $d30_int) AS num_100_30d,
        SUM(num_25) FILTER (WHERE date >= $d30_int) AS num_25_30d,
        SUM(num_unq) FILTER (WHERE date >= $d30_int) AS num_unq_30d,
        SUM(num_25 + num_50 + num_75 + num_985 + num_100) FILTER (WHERE date >= $d30_int) AS total_songs_30d,
        SUM(num_25 + num_50 + num_75 + num_985 + num_100) FILTER (WHERE date >= $d7_int) AS total_songs_7d
    FROM logs_filtered
    GROUP BY msno
)
SELECT
    c.msno,
    CASE WHEN m.msno IS NOT NULL THEN 1 ELSE 0 END AS has_member_record,
    m.city,
    m.registered_via,
    m.age_clean,
    m.has_valid_age,
    COALESCE(m.gender_clean, 'unknown') AS gender_clean,
    m.tenure_days,
    CASE WHEN t.msno IS NOT NULL THEN 1 ELSE 0 END AS has_tx_history,
    COALESCE(t.tx_count_all, 0) AS tx_count_all,
    COALESCE(t.tx_count_90d, 0) AS tx_count_90d,
    COALESCE(t.tx_count_30d, 0) AS tx_count_30d,
    COALESCE(t.cancel_count_all, 0) AS cancel_count_all,
    COALESCE(t.cancel_count_90d, 0) AS cancel_count_90d,
    t.auto_renew_rate,
    COALESCE(t.total_paid_all, 0) AS total_paid_all,
    COALESCE(t.total_paid_90d, 0) AS total_paid_90d,
    t.avg_paid_all,
    t.total_plan_days_all,
    COALESCE(t.free_tx_count, 0) AS free_tx_count,
    t.avg_discount_rate,
    t.days_since_last_tx,
    t.days_to_max_expire,
    tl.last_payment_method,
    tl.last_plan_days,
    tl.last_list_price,
    tl.last_paid_amount,
    tl.last_is_auto_renew,
    tl.last_is_cancel,
    tg.avg_days_between_tx,
    tg.max_days_between_tx,
    tg.last_tx_gap_days,
    CASE WHEN l.msno IS NOT NULL THEN 1 ELSE 0 END AS has_logs_90d,
    COALESCE(l.active_days_90d, 0) AS active_days_90d,
    COALESCE(l.active_days_30d, 0) AS active_days_30d,
    COALESCE(l.active_days_7d, 0) AS active_days_7d,
    l.recency_last_log_days,
    COALESCE(l.total_secs_90d, 0.0) AS total_secs_90d,
    COALESCE(l.total_secs_30d, 0.0) AS total_secs_30d,
    COALESCE(l.total_secs_7d, 0.0) AS total_secs_7d,
    COALESCE(l.total_songs_30d, 0) AS total_songs_30d,
    COALESCE(l.total_songs_7d, 0) AS total_songs_7d,
    t.cancel_count_all * 1.0 / NULLIF(t.tx_count_all, 0) AS cancel_rate_all,
    tl.last_paid_amount * 1.0 / NULLIF(t.avg_paid_all, 0) AS last_paid_vs_avg_ratio,
    (t.tx_count_30d * 1.0) / NULLIF(t.tx_count_90d / 3.0, 0) AS tx_freq_momentum_30v90,
    l.total_secs_30d / NULLIF(l.active_days_30d, 0) AS avg_secs_per_active_day_30d,
    l.num_100_30d * 1.0 / NULLIF(l.total_songs_30d, 0) AS song_completion_rate_30d,
    l.num_25_30d * 1.0 / NULLIF(l.total_songs_30d, 0) AS early_skip_rate_30d,
    l.num_unq_30d * 1.0 / NULLIF(l.total_songs_30d, 0) AS song_diversity_rate_30d,
    (COALESCE(l.total_secs_7d, 0.0) / 7.0) / NULLIF(l.total_secs_30d / 30.0, 0) AS secs_momentum_7v30,
    (COALESCE(l.total_secs_30d, 0.0) / 30.0) / NULLIF(l.total_secs_90d / 90.0, 0) AS secs_momentum_30v90,
    (COALESCE(l.active_days_7d, 0) / 7.0) / NULLIF(l.active_days_30d / 30.0, 0) AS active_days_momentum_7v30
FROM cohort c
LEFT JOIN clean_members m ON c.msno = m.msno
LEFT JOIN tx_agg t ON c.msno = t.msno
LEFT JOIN tx_latest tl ON c.msno = tl.msno
LEFT JOIN tx_gap_agg tg ON c.msno = tg.msno
LEFT JOIN logs_agg l ON c.msno = l.msno
"""


def build_features_from_raw_parquet(
    cohort_path: str,
    members_path: str,
    tx_path: str,
    logs_path: str,
    cutoff_date: str,
) -> pd.DataFrame:
    """Execute the Point-in-Time DuckDB SQL pipeline on raw company parquet files."""
    import duckdb

    dt = datetime.strptime(cutoff_date, "%Y-%m-%d")
    params = {
        "cohort_path": cohort_path,
        "members_path": members_path,
        "tx_path": tx_path,
        "logs_path": logs_path,
        "cutoff_date": cutoff_date,
        "cutoff_int": int(dt.strftime("%Y%m%d")),
        "d7_int": int((dt - timedelta(days=6)).strftime("%Y%m%d")),
        "d30_int": int((dt - timedelta(days=29)).strftime("%Y%m%d")),
        "d90_int": int((dt - timedelta(days=89)).strftime("%Y%m%d")),
    }
    con = duckdb.connect()
    return con.execute(SQL_RAW_TO_FEATURES, params).df()


def recommend_action_for_row(row: Dict[str, Any]) -> Dict[str, str]:
    """Translate risk signals / SHAP drivers into an operational retention playbook."""
    auto_renew = row.get("last_is_auto_renew", 1)
    is_cancel = row.get("last_is_cancel", 0)
    active_30d = row.get("active_days_30d", 10)
    mom = row.get("secs_momentum_7v30", 1.0)
    roi = row.get("expected_net_roi", 0.0)

    if roi <= 0:
        return {
            "action_code": "DO_NOT_TARGET",
            "title_ar": "عدم الاستهداف (عائد سلبي)",
            "playbook_ar": "تكلفة العرض تتجاوز العائد المتوقع؛ يترك للمراقبة السلبية فقط.",
        }
    if is_cancel == 1:
        return {
            "action_code": "URGENT_WINBACK",
            "title_ar": "تدخل فوري من خدمة العملاء + عرض استبقاء",
            "playbook_ar": "العميل ألغى الاشتراك يدوياً؛ التواصل خلال 24 ساعة لمعرفة سبب الإلغاء وتقديم باقة مرنة.",
        }
    if active_30d is not None and float(active_30d) <= 2:
        return {
            "action_code": "REACTIVATION_CAMPAIGN",
            "title_ar": "حملة إعادة تفعيل المحتوى + تفعيل التجديد التلقائي",
            "playbook_ar": "العميل خامل (استخدام شبه صفري)؛ إرسال محتوى مخصص منخفض التكلفة قبل تقديم خصم مالي.",
        }
    if auto_renew == 0:
        return {
            "action_code": "AUTO_RENEW_INCENTIVE",
            "title_ar": "حافز لتفعيل التجديد التلقائي",
            "playbook_ar": "التجديد التلقائي معطل؛ عرض خصم بسيط أو أيام إضافية مجانية عند ربط التجديد التلقائي.",
        }
    if mom is not None and not pd.isna(mom) and float(mom) < 0.65:
        return {
            "action_code": "ENGAGEMENT_NUDGE",
            "title_ar": "رسالة تنشيط مبكرة (تراجع زخم الاستخدام)",
            "playbook_ar": "تراجع النشاط الأسبوعي بأكثر من 35%؛ إرسال إشعار ذكي بمزايا غير مستغلة.",
        }
    return {
        "action_code": "TARGETED_DISCOUNT",
        "title_ar": "عرض خصم ولاء مخصص",
        "playbook_ar": "احتمال مغادرة مرتفع وقيمة اشتراك عالية؛ تقديم عرض تجديد مخصص.",
    }


class RetentionEngine:
    """Manages Live Model Artifacts, Custom Company Retraining, ROI Optimization & SHAP."""

    REQUIRED_FILES = [
        "best_lgb.pkl",
        "cb_bal.pkl",
        "iso_lgb.pkl",
        "platt_cb.pkl",
        "cat_dtypes.pkl",
        "data_contract.json",
    ]

    def __init__(self, artifact_dir: str):
        self.artifact_dir = artifact_dir
        self.custom_models_dir = os.path.join(
            os.path.dirname(os.path.abspath(artifact_dir)), "custom_models"
        )
        os.makedirs(self.custom_models_dir, exist_ok=True)
        self.mode = "DEMO"
        self.contract: Dict[str, Any] = {"roi_policy": dict(DEFAULT_POLICY)}
        self.best_lgb = None
        self.cb_bal = None
        self.iso_lgb = None
        self.platt_cb = None
        self.cat_dtypes = None
        self.explainer = None
        self.custom_model = None
        self.custom_calibrator = None
        self.custom_features: List[str] = []
        self.custom_cat_cols: List[str] = []
        self.custom_cat_dtypes: Dict[str, Any] = {}
        self.custom_metrics: Dict[str, Any] = {}
        self.custom_model_name: Optional[str] = None
        self.custom_model_slug: Optional[str] = None
        self.custom_id_col: Optional[str] = None
        self.custom_value_col: Optional[str] = None
        self.load_artifacts()

    def artifacts_present(self) -> Dict[str, bool]:
        return {f: os.path.exists(os.path.join(self.artifact_dir, f)) for f in self.REQUIRED_FILES}

    def load_artifacts(self) -> bool:
        self.custom_model_name = None
        self.custom_model_slug = None
        status = self.artifacts_present()
        if not all(status.values()):
            self.mode = "DEMO"
            return False
        import joblib
        import shap

        self.best_lgb = joblib.load(os.path.join(self.artifact_dir, "best_lgb.pkl"))
        self.cb_bal = joblib.load(os.path.join(self.artifact_dir, "cb_bal.pkl"))
        self.iso_lgb = joblib.load(os.path.join(self.artifact_dir, "iso_lgb.pkl"))
        self.platt_cb = joblib.load(os.path.join(self.artifact_dir, "platt_cb.pkl"))
        self.cat_dtypes = joblib.load(os.path.join(self.artifact_dir, "cat_dtypes.pkl"))
        with open(os.path.join(self.artifact_dir, "data_contract.json"), "r", encoding="utf-8") as f:
            self.contract = json.load(f)
        self.explainer = shap.TreeExplainer(self.best_lgb)
        self.mode = "LIVE"
        return True

    def get_active_model_info(self) -> Dict[str, Any]:
        if self.mode == "CUSTOM_TRAINED":
            return {
                "mode": "CUSTOM_TRAINED",
                "name": self.custom_model_name or "نموذج مخصص",
                "slug": self.custom_model_slug,
                "id_col": self.custom_id_col,
                "value_col": self.custom_value_col,
                "features_count": len(self.custom_features),
            }
        if self.mode == "LIVE":
            return {
                "mode": "LIVE",
                "name": "النموذج الإنتاجي الأساسي",
                "slug": None,
                "id_col": "msno",
                "value_col": "last_paid_amount",
                "features_count": len(self.contract.get("feature_cols", [])),
            }
        return {
            "mode": "DEMO",
            "name": "وضع العرض التجريبي",
            "slug": None,
            "id_col": "msno",
            "value_col": "last_paid_amount",
            "features_count": 0,
        }

    def _make_slug(self, name: str) -> str:
        cleaned = re.sub(r"[^\w\u0600-\u06FF-]+", "_", (name or "").strip())
        cleaned = re.sub(r"_+", "_", cleaned).strip("_-")[:50]
        if not cleaned:
            return f"model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        return cleaned

    def _safe_model_paths(self, slug: str) -> Tuple[str, str]:
        if not slug or "/" in slug or "\\" in slug or ".." in slug:
            raise ValueError("معرّف النموذج غير صالح.")
        base_real = os.path.realpath(self.custom_models_dir)
        bundle_path = os.path.realpath(os.path.join(self.custom_models_dir, f"{slug}.rtnmodel"))
        meta_path = os.path.realpath(os.path.join(self.custom_models_dir, f"{slug}.meta.json"))
        if not bundle_path.startswith(base_real + os.sep) or not meta_path.startswith(base_real + os.sep):
            raise ValueError("مسار النموذج خارج المجلد المسموح.")
        return bundle_path, meta_path

    def save_current_custom_model(self, model_name: Optional[str] = None) -> Dict[str, Any]:
        if self.custom_model is None:
            raise ValueError("لا يوجد نموذج مخصص مدرّب في الذاكرة لحفظه.")
        import joblib

        display_name = (model_name or self.custom_model_name or "").strip()
        if not display_name:
            display_name = f"نموذج مخصص {datetime.now().strftime('%Y-%m-%d %H:%M')}"
        slug = self._make_slug(display_name)
        bundle_path, meta_path = self._safe_model_paths(slug)
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        bundle = {
            "model_name": display_name,
            "slug": slug,
            "created_at": created_at,
            "model": self.custom_model,
            "calibrator": self.custom_calibrator,
            "features": self.custom_features,
            "cat_cols": self.custom_cat_cols,
            "cat_dtypes": self.custom_cat_dtypes,
            "id_col": self.custom_id_col,
            "value_col": self.custom_value_col,
            "metrics": self.custom_metrics,
        }
        joblib.dump(bundle, bundle_path)
        size_kb = round(os.path.getsize(bundle_path) / 1024.0, 1)

        meta = {
            "slug": slug,
            "model_name": display_name,
            "created_at": created_at,
            "id_col": self.custom_id_col,
            "value_col": self.custom_value_col,
            "features_count": len(self.custom_features),
            "metrics": self.custom_metrics,
            "file_size_kb": size_kb,
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        self.custom_model_name = display_name
        self.custom_model_slug = slug
        meta["is_active"] = (self.mode == "CUSTOM_TRAINED" and self.custom_model_slug == slug)
        return meta

    def list_saved_custom_models(self) -> List[Dict[str, Any]]:
        models: List[Dict[str, Any]] = []
        if not os.path.isdir(self.custom_models_dir):
            return models
        for fname in os.listdir(self.custom_models_dir):
            if not fname.endswith(".meta.json"):
                continue
            meta_path = os.path.join(self.custom_models_dir, fname)
            slug = fname[: -len(".meta.json")]
            bundle_path = os.path.join(self.custom_models_dir, f"{slug}.rtnmodel")
            if not os.path.exists(bundle_path):
                continue
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                meta["slug"] = meta.get("slug") or slug
                meta["is_active"] = (self.mode == "CUSTOM_TRAINED" and self.custom_model_slug == meta["slug"])
                models.append(meta)
            except Exception:
                continue
        models.sort(key=lambda m: m.get("created_at", ""), reverse=True)
        return models

    def load_saved_custom_model(self, slug: str) -> Dict[str, Any]:
        import joblib
        import shap

        bundle_path, _ = self._safe_model_paths(slug)
        if not os.path.exists(bundle_path):
            raise FileNotFoundError("ملف النموذج المحفوظ غير موجود.")
        bundle = joblib.load(bundle_path)
        self.custom_model = bundle["model"]
        self.custom_calibrator = bundle.get("calibrator")
        self.custom_features = list(bundle["features"])
        self.custom_cat_cols = list(bundle.get("cat_cols", []))
        self.custom_cat_dtypes = dict(bundle.get("cat_dtypes", {}))
        self.custom_id_col = bundle.get("id_col")
        self.custom_value_col = bundle.get("value_col")
        self.custom_metrics = dict(bundle.get("metrics", {}))
        self.custom_model_name = bundle.get("model_name") or slug
        self.custom_model_slug = slug
        self.explainer = shap.TreeExplainer(self.custom_model)
        self.mode = "CUSTOM_TRAINED"
        return self.get_active_model_info()

    def import_custom_model_bytes(self, filename: str, raw_bytes: bytes) -> Dict[str, Any]:
        import joblib

        if not raw_bytes:
            raise ValueError("الملف المرفوع فارغ.")
        try:
            bundle = joblib.load(io.BytesIO(raw_bytes))
        except Exception as e:
            raise ValueError(f"تعذّر قراءة حزمة النموذج: {e}")
        required_keys = {"model", "features", "id_col", "metrics"}
        if not isinstance(bundle, dict) or not required_keys.issubset(bundle.keys()):
            raise ValueError("حزمة النموذج غير صالحة أو ينقصها عناصر أساسية.")

        stem = os.path.splitext(os.path.basename(filename or ""))[0]
        display_name = (bundle.get("model_name") or stem or "").strip()
        if not display_name:
            display_name = f"نموذج مستورد {datetime.now().strftime('%Y-%m-%d %H:%M')}"
        slug = self._make_slug(display_name)
        bundle_path, meta_path = self._safe_model_paths(slug)
        created_at = bundle.get("created_at") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        bundle["model_name"] = display_name
        bundle["slug"] = slug
        bundle["created_at"] = created_at

        joblib.dump(bundle, bundle_path)
        size_kb = round(os.path.getsize(bundle_path) / 1024.0, 1)
        meta = {
            "slug": slug,
            "model_name": display_name,
            "created_at": created_at,
            "id_col": bundle.get("id_col"),
            "value_col": bundle.get("value_col"),
            "features_count": len(bundle.get("features", [])),
            "metrics": bundle.get("metrics", {}),
            "file_size_kb": size_kb,
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        meta["is_active"] = (self.mode == "CUSTOM_TRAINED" and self.custom_model_slug == slug)
        return meta

    def delete_saved_custom_model(self, slug: str) -> bool:
        bundle_path, meta_path = self._safe_model_paths(slug)
        deleted = False
        if os.path.exists(bundle_path):
            os.remove(bundle_path)
            deleted = True
        if os.path.exists(meta_path):
            os.remove(meta_path)
            deleted = True
        if self.custom_model_slug == slug:
            self.custom_model = None
            self.custom_calibrator = None
            self.custom_features = []
            self.custom_cat_cols = []
            self.custom_cat_dtypes = {}
            self.custom_id_col = None
            self.custom_value_col = None
            self.custom_metrics = {}
            self.load_artifacts()
        return deleted

    def generate_demo_dataset(self, n: int = 450) -> pd.DataFrame:
        """Creates a realistic synthetic sample matching the full 51-feature schema for LIVE & DEMO testing."""
        rng = np.random.RandomState(42)
        auto_renew = rng.choice([0, 1], size=n, p=[0.35, 0.65])
        is_cancel = rng.choice([0, 1], size=n, p=[0.88, 0.12])
        active_30 = rng.poisson(12, size=n)
        active_7 = np.minimum(active_30, rng.poisson(3, size=n))
        active_90 = active_30 + rng.poisson(22, size=n)
        paid = rng.choice([99.0, 149.0, 180.0, 299.0, 499.0], size=n, p=[0.15, 0.45, 0.2, 0.12, 0.08])
        plan_days = np.where(paid >= 400, 90, 30)
        days_since = np.where(auto_renew == 0, rng.randint(25, 420, size=n), rng.randint(1, 35, size=n))
        tx_all = rng.randint(1, 24, size=n)
        tx_90 = np.minimum(tx_all, rng.randint(0, 4, size=n))
        tx_30 = np.minimum(tx_90, rng.randint(0, 2, size=n))
        total_songs_30 = active_30 * rng.randint(5, 35, size=n)
        total_songs_7 = active_7 * rng.randint(5, 35, size=n)
        total_secs_30 = total_songs_30 * rng.uniform(140, 240, size=n)
        total_secs_7 = total_songs_7 * rng.uniform(140, 240, size=n)
        total_secs_90 = total_secs_30 + rng.uniform(0, 40000, size=n)

        def _pick_cat(col_name, fallback):
            if self.cat_dtypes and col_name in self.cat_dtypes:
                cats = [x for x in self.cat_dtypes[col_name].categories if x not in ("-1", "unknown")]
                if cats:
                    chosen = rng.choice(cats, size=n)
                    if col_name != "gender_clean":
                        return pd.to_numeric(chosen, errors="coerce")
                    return chosen
            return rng.choice(fallback, size=n)

        df = pd.DataFrame({
            "msno": [f"CUST_{10000 + i}" for i in range(n)],
            "has_member_record": np.ones(n, dtype=int),
            "city": _pick_cat("city", [1, 4, 5, 13, 15, 22]),
            "registered_via": _pick_cat("registered_via", [3, 4, 7, 9]),
            "age_clean": rng.choice([22.0, 26.0, 31.0, 38.0, np.nan], size=n),
            "has_valid_age": rng.choice([1, 1, 1, 0], size=n),
            "gender_clean": _pick_cat("gender_clean", ["male", "female", "unknown"]),
            "tenure_days": rng.randint(30, 1500, size=n).astype(float),
            "has_tx_history": np.ones(n, dtype=int),
            "tx_count_all": tx_all,
            "tx_count_90d": tx_90,
            "tx_count_30d": tx_30,
            "cancel_count_all": is_cancel + rng.choice([0, 1], size=n, p=[0.9, 0.1]),
            "cancel_count_90d": is_cancel,
            "auto_renew_rate": np.where(auto_renew == 1, rng.uniform(0.7, 1.0, size=n), rng.uniform(0.0, 0.4, size=n)),
            "total_paid_all": paid * tx_all,
            "total_paid_90d": np.where(days_since > 90, 0.0, paid * np.maximum(tx_90, 1)),
            "avg_paid_all": paid * rng.uniform(0.9, 1.1, size=n),
            "total_plan_days_all": plan_days * tx_all,
            "free_tx_count": rng.choice([0, 0, 0, 1], size=n),
            "avg_discount_rate": rng.uniform(0.0, 0.15, size=n),
            "days_since_last_tx": days_since.astype(float),
            "days_to_max_expire": rng.randint(1, 35, size=n).astype(float),
            "last_payment_method": _pick_cat("last_payment_method", [36, 38, 39, 40, 41]),
            "last_plan_days": plan_days,
            "last_list_price": paid,
            "last_paid_amount": paid,
            "last_is_auto_renew": auto_renew,
            "last_is_cancel": is_cancel,
            "avg_days_between_tx": rng.uniform(28, 45, size=n),
            "max_days_between_tx": rng.uniform(30, 90, size=n),
            "last_tx_gap_days": rng.uniform(28, 60, size=n),
            "has_logs_90d": np.where(active_90 > 0, 1, 0),
            "active_days_90d": active_90,
            "active_days_30d": active_30,
            "active_days_7d": active_7,
            "recency_last_log_days": np.where(active_30 == 0, np.nan, rng.randint(0, 18, size=n)),
            "total_secs_90d": total_secs_90,
            "total_secs_30d": total_secs_30,
            "total_secs_7d": total_secs_7,
            "total_songs_30d": total_songs_30,
            "total_songs_7d": total_songs_7,
            "cancel_rate_all": is_cancel / np.maximum(tx_all, 1),
            "last_paid_vs_avg_ratio": rng.uniform(0.85, 1.15, size=n),
            "tx_freq_momentum_30v90": tx_30 / np.maximum(tx_90 / 3.0, 0.1),
            "avg_secs_per_active_day_30d": np.where(active_30 > 0, total_secs_30 / np.maximum(active_30, 1), np.nan),
            "song_completion_rate_30d": np.where(total_songs_30 > 0, rng.uniform(0.4, 0.9, size=n), np.nan),
            "early_skip_rate_30d": np.where(total_songs_30 > 0, rng.uniform(0.05, 0.35, size=n), np.nan),
            "song_diversity_rate_30d": np.where(total_songs_30 > 0, rng.uniform(0.3, 0.85, size=n), np.nan),
            "secs_momentum_7v30": np.round((active_7 / 7.0) / np.maximum(active_30 / 30.0, 0.1), 3),
            "secs_momentum_30v90": np.round((active_30 / 30.0) / np.maximum(active_90 / 90.0, 0.1), 3),
            "active_days_momentum_7v30": np.round((active_7 / 7.0) / np.maximum(active_30 / 30.0, 0.1), 3),
        })
        raw_logit = (
            -2.4
            + 2.1 * (1 - df["last_is_auto_renew"])
            + 1.6 * df["last_is_cancel"]
            + 0.004 * df["days_since_last_tx"]
            - 0.08 * df["active_days_30d"]
            - 0.6 * np.clip(df["secs_momentum_7v30"], 0, 2)
            + rng.normal(0, 0.35, size=n)
        )
        df["_demo_prob"] = 1.0 / (1.0 + np.exp(-raw_logit))
        return df

    def validate_schema(self, df: pd.DataFrame) -> Dict[str, Any]:
        if self.mode != "LIVE":
            return {"status": "DEMO_OK", "null_alerts": []}
        feat_cols = self.contract["feature_cols"]
        missing = [c for c in feat_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required schema columns ({len(missing)}): {missing[:8]}")
        alerts = []
        max_nulls = self.contract.get("max_allowed_null_rate", {})
        for c in feat_cols:
            nr = float(df[c].isna().mean())
            if c in max_nulls and nr > max_nulls[c]:
                alerts.append({"column": c, "null_rate": round(nr, 3), "limit": max_nulls[c]})
        return {"status": "LIVE_OK", "columns_checked": len(feat_cols), "null_alerts": alerts}

    def score_dataframe(
        self,
        df: pd.DataFrame,
        ltv_months: float = 3.0,
        success_rate: float = 0.35,
        offer_cost: float = 30.0,
        budget_limit: Optional[float] = None,
    ) -> Dict[str, Any]:
        if self.mode == "LIVE":
            from scipy.special import logit

            schema_res = self.validate_schema(df)
            feat_cols = self.contract["feature_cols"]
            num_cols = self.contract["num_cols"]
            cat_cols = self.contract["cat_cols"]

            X_lgb = df[feat_cols].copy()
            X_cb = df[feat_cols].copy()
            X_lgb[num_cols] = X_lgb[num_cols].replace([np.inf, -np.inf], np.nan)
            X_cb[num_cols] = X_cb[num_cols].replace([np.inf, -np.inf], np.nan)

            for c in cat_cols:
                if c == "gender_clean":
                    vals = X_lgb[c].fillna("unknown").astype(str)
                else:
                    vals = pd.to_numeric(X_lgb[c], errors="coerce").fillna(-1).astype(int).astype(str)
                X_lgb[c] = vals.astype(self.cat_dtypes[c])
                X_cb[c] = vals.astype(str)

            p_lgb = self.iso_lgb.predict(self.best_lgb.predict_proba(X_lgb)[:, 1])
            p_cb_raw = self.cb_bal.predict_proba(X_cb)[:, 1]
            p_cb = self.platt_cb.predict_proba(
                logit(np.clip(p_cb_raw, 1e-6, 1 - 1e-6)).reshape(-1, 1)
            )[:, 1]
            probs = 0.5 * p_lgb + 0.5 * p_cb
            X_for_shap = X_lgb
        elif self.mode == "CUSTOM_TRAINED" and self.custom_model is not None:
            missing = [c for c in self.custom_features if c not in df.columns]
            if missing:
                raise ValueError(
                    f"الملف لا يطابق أعمدة النموذج النشط؛ أعمدة مفقودة ({len(missing)}): {missing[:6]}"
                )
            schema_res = {"status": "CUSTOM_MODEL_OK", "columns_checked": len(self.custom_features), "null_alerts": []}
            X_cust = df[self.custom_features].copy()
            for c in self.custom_features:
                if c not in self.custom_cat_cols:
                    X_cust[c] = pd.to_numeric(X_cust[c], errors="coerce")
            for c in self.custom_cat_cols:
                vals = X_cust[c].astype(str).replace({"nan": "unknown", "None": "unknown", "": "unknown", " ": "unknown"}).fillna("unknown")
                X_cust[c] = vals.astype(self.custom_cat_dtypes[c]) if c in self.custom_cat_dtypes else vals.astype("category")
            raw_p = self.custom_model.predict_proba(X_cust)[:, 1]
            probs = self.custom_calibrator.predict(raw_p) if self.custom_calibrator is not None else raw_p
            X_for_shap = X_cust
        else:
            schema_res = {"status": "DEMO_MODE", "null_alerts": []}
            probs = df["_demo_prob"].values if "_demo_prob" in df.columns else np.full(len(df), 0.15)
            X_for_shap = None

        if self.mode == "CUSTOM_TRAINED" and self.custom_value_col and self.custom_value_col in df.columns:
            raw_monthly = pd.to_numeric(df[self.custom_value_col], errors="coerce").fillna(149.0).values
            monthly_val = np.clip(np.where(raw_monthly > 0, raw_monthly, 149.0), 1.0, 10000.0)
        else:
            plan_days = df["last_plan_days"].fillna(30).clip(7, 365).values if "last_plan_days" in df.columns else np.full(len(df), 30.0)
            paid_amt = df["last_paid_amount"].fillna(149).values if "last_paid_amount" in df.columns else np.full(len(df), 149.0)
            raw_monthly = np.where(paid_amt > 0, paid_amt * (30.0 / plan_days), 149.0)
            monthly_val = np.clip(raw_monthly, 1.0, 10000.0) if self.mode == "CUSTOM_TRAINED" else np.clip(raw_monthly, 50.0, 500.0)

        expected_roi = (probs * success_rate * monthly_val * ltv_months) - offer_cost
        if self.mode == "CUSTOM_TRAINED" and self.custom_id_col and self.custom_id_col in df.columns:
            id_col = self.custom_id_col
        else:
            id_col = "msno" if "msno" in df.columns else ("customer_id" if "customer_id" in df.columns else None)
        ids = df[id_col].astype(str).tolist() if id_col else [f"ROW_{i}" for i in range(len(df))]

        out = df.copy()
        out["customer_id"] = ids
        out["churn_prob"] = np.round(probs, 4)
        out["monthly_val"] = np.round(monthly_val, 1)
        out["expected_net_roi"] = np.round(expected_roi, 2)
        sort_order = np.argsort(-expected_roi)
        out = out.iloc[sort_order].reset_index(drop=True)
        if X_for_shap is not None:
            X_for_shap = X_for_shap.iloc[sort_order].reset_index(drop=True)

        positive_mask = out["expected_net_roi"] > 0
        if budget_limit is not None and budget_limit >= 0:
            max_targets = int(budget_limit // max(offer_cost, 1e-6))
            eligible_idx = out[positive_mask].head(max_targets).index
            out["targeted"] = out.index.isin(eligible_idx)
        else:
            out["targeted"] = positive_mask

        targeted_df = out[out["targeted"]]
        total_cost = float(len(targeted_df) * offer_cost)
        expected_saved = float((targeted_df["churn_prob"] * success_rate * targeted_df["monthly_val"] * ltv_months).sum())
        expected_net_profit = expected_saved - total_cost

        # Build concise records + action recommendations for UI
        records = []
        for idx, row in out.head(200).iterrows():
            rdict = row.to_dict()
            rec = recommend_action_for_row(rdict)
            records.append({
                "rank": idx + 1,
                "customer_id": str(row["customer_id"]),
                "churn_prob": float(row["churn_prob"]),
                "monthly_val": float(row["monthly_val"]),
                "expected_net_roi": float(row["expected_net_roi"]),
                "targeted": bool(row["targeted"]),
                "action_code": rec["action_code"],
                "action_title": rec["title_ar"],
                "playbook": rec["playbook_ar"],
                "last_is_auto_renew": None if pd.isna(rdict.get("last_is_auto_renew")) else int(rdict["last_is_auto_renew"]),
                "last_is_cancel": None if pd.isna(rdict.get("last_is_cancel")) else int(rdict["last_is_cancel"]),
                "active_days_30d": None if pd.isna(rdict.get("active_days_30d")) else int(rdict["active_days_30d"]),
                "days_since_last_tx": None if pd.isna(rdict.get("days_since_last_tx")) else int(rdict["days_since_last_tx"]),
            })

        return {
            "mode": self.mode,
            "active_model": self.get_active_model_info(),
            "schema": schema_res,
            "kpis": {
                "total_customers": int(len(out)),
                "eligible_positive_roi": int(positive_mask.sum()),
                "targeted_customers": int(len(targeted_df)),
                "avg_churn_prob_pct": round(float(out["churn_prob"].mean() * 100), 2),
                "total_campaign_cost": round(total_cost, 1),
                "expected_saved_revenue": round(expected_saved, 1),
                "expected_net_profit": round(expected_net_profit, 1),
                "roi_multiple": round(expected_saved / total_cost, 2) if total_cost > 0 else 0.0,
            },
            "records": records,
            "full_scored_df": out,
            "X_for_shap": X_for_shap,
        }

    def explain_customer(self, scored_result: Dict[str, Any], customer_id: str) -> Dict[str, Any]:
        out_df: pd.DataFrame = scored_result["full_scored_df"]
        matches = out_df.index[out_df["customer_id"] == customer_id].tolist()
        if not matches:
            raise KeyError(f"Customer {customer_id} not found")
        row_pos = matches[0]
        row = out_df.iloc[row_pos].to_dict()
        rec = recommend_action_for_row(row)

        drivers = []
        if self.explainer is not None and scored_result["X_for_shap"] is not None:
            # Match original df index before sorting if needed, or compute on aligned row
            X_all = scored_result["X_for_shap"]
            orig_row = X_all.iloc[[row_pos]] if row_pos < len(X_all) else X_all.iloc[[0]]
            sv = self.explainer(orig_row)[0]
            pairs = sorted(
                zip(orig_row.columns.tolist(), orig_row.iloc[0].tolist(), sv.values.tolist()),
                key=lambda x: abs(x[2]),
                reverse=True,
            )[:8]
            for feat, val, impact in pairs:
                drivers.append({
                    "feature": feat,
                    "value": "NaN" if pd.isna(val) else str(round(float(val), 3) if isinstance(val, (int, float, np.number)) else val),
                    "impact": round(float(impact), 4),
                    "direction": "increases_risk" if impact > 0 else "reduces_risk",
                })
        else:
            # Transparent heuristic breakdown in Demo Mode
            candidates = [
                ("last_is_auto_renew", row.get("last_is_auto_renew", 1), 2.1 if row.get("last_is_auto_renew", 1) == 0 else -0.6),
                ("last_is_cancel", row.get("last_is_cancel", 0), 1.6 if row.get("last_is_cancel", 0) == 1 else -0.2),
                ("days_since_last_tx", row.get("days_since_last_tx", 15), 0.8 if (row.get("days_since_last_tx") or 0) > 60 else -0.4),
                ("active_days_30d", row.get("active_days_30d", 10), 0.7 if (row.get("active_days_30d") or 0) <= 3 else -0.7),
                ("secs_momentum_7v30", row.get("secs_momentum_7v30", 1.0), 0.5 if (row.get("secs_momentum_7v30") or 1.0) < 0.6 else -0.3),
            ]
            for feat, val, imp in sorted(candidates, key=lambda x: abs(x[2]), reverse=True):
                drivers.append({
                    "feature": feat,
                    "value": str(val),
                    "impact": round(float(imp), 4),
                    "direction": "increases_risk" if imp > 0 else "reduces_risk",
                })

        return {
            "customer_id": customer_id,
            "churn_prob": float(row["churn_prob"]),
            "monthly_val": float(row["monthly_val"]),
            "expected_net_roi": float(row["expected_net_roi"]),
            "recommendation": rec,
            "drivers": drivers,
        }

    def fit_custom_company_dataset(
        self,
        df: pd.DataFrame,
        id_col: str,
        target_col: str,
        value_col: Optional[str] = None,
        time_col: Optional[str] = None,
        model_name: Optional[str] = None,
        save_model: bool = True,
    ) -> Dict[str, Any]:
        """
        Adapts the blueprint to ANY new company's churn dataset using Time-Based / Stratified split,
        LightGBM + Isotonic Calibration, and switches engine into CUSTOM_TRAINED mode.
        """
        import lightgbm as lgb
        import shap
        from sklearn.isotonic import IsotonicRegression
        from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
        from sklearn.model_selection import train_test_split

        work = df.copy()
        if id_col not in work.columns or target_col not in work.columns:
            raise ValueError("Selected ID or Target column does not exist in uploaded dataset.")

        drop_cols = {id_col, target_col}
        if time_col and time_col in work.columns:
            work = work.sort_values(time_col).reset_index(drop=True)
            drop_cols.add(time_col)

        feat_cols = [c for c in work.columns if c not in drop_cols]
        # Auto-convert numeric strings containing blank spaces (e.g. Telco TotalCharges ' ')
        for c in feat_cols:
            if pd.api.types.is_string_dtype(work[c]) or pd.api.types.is_object_dtype(work[c]):
                cleaned_s = work[c].astype(str).str.strip().replace({"": np.nan, "nan": np.nan, "None": np.nan})
                parsed = pd.to_numeric(cleaned_s, errors="coerce")
                non_empty = cleaned_s.notna().sum()
                if non_empty > 0 and (parsed.notna().sum() / non_empty) >= 0.85:
                    work[c] = parsed

        cat_cols = [
            c for c in feat_cols
            if pd.api.types.is_string_dtype(work[c]) or pd.api.types.is_object_dtype(work[c]) or isinstance(work[c].dtype, pd.CategoricalDtype)
        ]
        cat_dtypes = {}
        for c in cat_cols:
            vals = work[c].astype(str).str.strip().replace({"nan": "unknown", "None": "unknown", "": "unknown"}).fillna("unknown")
            dt = pd.CategoricalDtype(categories=sorted(vals.unique()))
            cat_dtypes[c] = dt
            work[c] = vals.astype(dt)

        raw_y = work[target_col]
        if pd.api.types.is_numeric_dtype(raw_y):
            y = (raw_y.fillna(0) > 0).astype(int).values
        else:
            y_str = raw_y.astype(str).str.strip().str.lower()
            y = y_str.isin(["1", "yes", "true", "y", "churn", "churned"]).astype(int).values
        if len(np.unique(y)) < 2:
            raise ValueError("Target column must contain at least 2 classes (e.g. 0/1 or Yes/No).")
        X = work[feat_cols]

        if time_col and time_col in df.columns:
            # Strict Time-Based Split (70% train, 15% val, 15% test)
            n = len(work)
            n_tr, n_va = int(0.70 * n), int(0.85 * n)
            X_tr, y_tr = X.iloc[:n_tr], y[:n_tr]
            X_va, y_va = X.iloc[n_tr:n_va], y[n_tr:n_va]
            X_te, y_te = X.iloc[n_va:], y[n_va:]
        else:
            X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
            X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=42, stratify=y_tmp)

        model = lgb.LGBMClassifier(
            n_estimators=600, learning_rate=0.05, num_leaves=31,
            random_state=42, n_jobs=-1, verbose=-1
        )
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(30, verbose=False)])

        p_va = model.predict_proba(X_va)[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip").fit(p_va, y_va)
        p_te = iso.predict(model.predict_proba(X_te)[:, 1])

        self.custom_model = model
        self.custom_calibrator = iso
        self.custom_features = feat_cols
        self.custom_cat_cols = cat_cols
        self.custom_cat_dtypes = cat_dtypes
        self.custom_id_col = id_col
        self.custom_value_col = value_col
        self.custom_model_name = (model_name or "").strip() or f"نموذج مخصص {datetime.now().strftime('%Y-%m-%d %H:%M')}"
        self.custom_model_slug = None
        self.explainer = shap.TreeExplainer(model)
        self.mode = "CUSTOM_TRAINED"

        # Prepare scoring view on the test/latest cohort
        eval_df = work.iloc[len(X_tr) + len(X_va):].copy() if (time_col and time_col in df.columns) else work.loc[X_te.index].copy()
        eval_df["msno"] = eval_df[id_col].astype(str)
        if value_col and value_col in eval_df.columns:
            eval_df["last_paid_amount"] = pd.to_numeric(eval_df[value_col], errors="coerce").fillna(149.0)
            eval_df["last_plan_days"] = 30

        self.custom_metrics = {
            "rows_total": int(len(work)),
            "features_used": len(feat_cols),
            "split_type": "Time-Based Split" if time_col else "Stratified Split",
            "test_pr_auc": round(float(average_precision_score(y_te, p_te)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_te, p_te)), 4),
            "test_brier": round(float(brier_score_loss(y_te, p_te)), 4),
            "churn_rate_pct": round(float(y.mean() * 100), 2),
        }
        saved_meta = self.save_current_custom_model(self.custom_model_name) if save_model else None
        return {"metrics": self.custom_metrics, "eval_df": eval_df, "saved_model": saved_meta}
