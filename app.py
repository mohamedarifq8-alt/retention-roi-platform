import io
import os
import secrets
import shutil
import tempfile
from typing import Any, Dict, Optional
from urllib.parse import quote

import pandas as pd
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel

from engine import RetentionEngine, build_features_from_raw_parquet

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR = os.path.join(BASE_DIR, "model_artifacts")
TEMPLATE_PATH = os.path.join(BASE_DIR, "templates", "index.html")
os.makedirs(ARTIFACT_DIR, exist_ok=True)

APP_USER = os.environ.get("APP_USER", "admin")
APP_PASS = os.environ.get("APP_PASS", "retention2026")

app = FastAPI(
    title="Retention ROI & Churn Intelligence Platform",
    description="Enterprise Customer Retention & ROI Decision Platform",
    version="2.0.0",
)

engine = RetentionEngine(ARTIFACT_DIR)
SESSIONS: Dict[str, Dict[str, Any]] = {}


def get_session(request: Request) -> Dict[str, Any]:
    token = request.cookies.get("session_token")
    if not token or token not in SESSIONS:
        raise HTTPException(status_code=401, detail="Authentication required")
    return SESSIONS[token]


class LoginRequest(BaseModel):
    username: str
    password: str


class RoiParamsRequest(BaseModel):
    ltv_months: float = 3.0
    success_rate: float = 0.35
    offer_cost: float = 30.0
    budget_limit: Optional[float] = None


class SaveCustomModelRequest(BaseModel):
    model_name: Optional[str] = None


def _read_uploaded_table(upload: UploadFile) -> pd.DataFrame:
    name = (upload.filename or "").lower()
    content = upload.file.read()
    buf = io.BytesIO(content)
    if name.endswith(".parquet"):
        return pd.read_parquet(buf)
    if name.endswith(".csv"):
        return pd.read_csv(buf)
    raise HTTPException(status_code=400, detail="Unsupported file format. Please upload .csv or .parquet")


ARTIFACT_PUBLIC_KEYS = {
    "best_lgb.pkl": "وحدة التنبؤ الأساسية",
    "cb_bal.pkl": "وحدة التنبؤ المساندة",
    "iso_lgb.pkl": "وحدة المعايرة الأولى",
    "platt_cb.pkl": "وحدة المعايرة الثانية",
    "cat_dtypes.pkl": "قاموس ترميز الفئات",
    "data_contract.json": "عقد التحقق من البيانات",
}


def _public_artifacts() -> Dict[str, bool]:
    raw = engine.artifacts_present()
    return {ARTIFACT_PUBLIC_KEYS.get(k, k): v for k, v in raw.items()}


def _serialize_result(res: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "mode": res["mode"],
        "active_model": res.get("active_model", engine.get_active_model_info()),
        "schema": res["schema"],
        "kpis": res["kpis"],
        "records": res["records"],
    }


@app.get("/", response_class=HTMLResponse)
def serve_ui():
    with open(TEMPLATE_PATH, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.post("/api/login")
def login(payload: LoginRequest, response: Response):
    if not (secrets.compare_digest(payload.username, APP_USER) and secrets.compare_digest(payload.password, APP_PASS)):
        raise HTTPException(status_code=401, detail="اسم المستخدم أو كلمة المرور غير صحيحة")

    token = secrets.token_urlsafe(32)
    if engine.mode == "CUSTOM_TRAINED":
        engine.load_artifacts()
    demo_df = engine.generate_demo_dataset(450)
    scored = engine.score_dataframe(demo_df, ltv_months=3.0, success_rate=0.35, offer_cost=30.0, budget_limit=4500.0)
    SESSIONS[token] = {
        "username": payload.username,
        "raw_df": demo_df,
        "scored": scored,
        "custom_upload_df": None,
    }
    response.set_cookie(key="session_token", value=token, httponly=True, samesite="lax")
    return {
        "authenticated": True,
        "username": payload.username,
        "engine_mode": engine.mode,
        "active_model": engine.get_active_model_info(),
        "artifacts": _public_artifacts(),
        "custom_models": engine.list_saved_custom_models(),
        "initial_data": _serialize_result(scored),
    }


@app.post("/api/logout")
def logout(request: Request, response: Response):
    token = request.cookies.get("session_token")
    if token and token in SESSIONS:
        SESSIONS.pop(token, None)
    response.delete_cookie("session_token")
    return {"authenticated": False}


@app.get("/api/status")
def status(request: Request):
    token = request.cookies.get("session_token")
    if not token or token not in SESSIONS:
        return {
            "authenticated": False,
            "engine_mode": engine.mode,
            "active_model": engine.get_active_model_info(),
            "artifacts": _public_artifacts(),
        }
    sess = SESSIONS[token]
    return {
        "authenticated": True,
        "username": sess["username"],
        "engine_mode": engine.mode,
        "active_model": engine.get_active_model_info(),
        "artifacts": _public_artifacts(),
        "custom_models": engine.list_saved_custom_models(),
        "custom_metrics": engine.custom_metrics,
        "data": _serialize_result(sess["scored"]) if sess.get("scored") else None,
    }


@app.post("/api/reload-artifacts")
def reload_artifacts(sess: Dict[str, Any] = Depends(get_session)):
    was_custom = engine.mode == "CUSTOM_TRAINED"
    loaded = engine.load_artifacts()
    if was_custom:
        sess["raw_df"] = None
        sess["scored"] = None
    return {
        "loaded": loaded,
        "engine_mode": engine.mode,
        "active_model": engine.get_active_model_info(),
        "artifacts": _public_artifacts(),
        "custom_models": engine.list_saved_custom_models(),
    }


@app.post("/api/load-demo")
def load_demo(params: RoiParamsRequest, sess: Dict[str, Any] = Depends(get_session)):
    engine.load_artifacts()
    if engine.mode == "CUSTOM_TRAINED":
        engine.mode = "DEMO"
    demo_df = engine.generate_demo_dataset(450)
    scored = engine.score_dataframe(
        demo_df,
        ltv_months=params.ltv_months,
        success_rate=params.success_rate,
        offer_cost=params.offer_cost,
        budget_limit=params.budget_limit,
    )
    sess["raw_df"] = demo_df
    sess["scored"] = scored
    return _serialize_result(scored)


@app.post("/api/recalculate-roi")
def recalculate_roi(params: RoiParamsRequest, sess: Dict[str, Any] = Depends(get_session)):
    if sess.get("raw_df") is None:
        raise HTTPException(status_code=400, detail="No active dataset loaded")
    scored = engine.score_dataframe(
        sess["raw_df"],
        ltv_months=params.ltv_months,
        success_rate=params.success_rate,
        offer_cost=params.offer_cost,
        budget_limit=params.budget_limit,
    )
    sess["scored"] = scored
    return _serialize_result(scored)


@app.post("/api/score-features")
def score_features(
    file: UploadFile = File(...),
    ltv_months: float = Form(3.0),
    success_rate: float = Form(0.35),
    offer_cost: float = Form(30.0),
    budget_limit: Optional[float] = Form(None),
    sess: Dict[str, Any] = Depends(get_session),
):
    df = _read_uploaded_table(file)
    try:
        scored = engine.score_dataframe(
            df,
            ltv_months=ltv_months,
            success_rate=success_rate,
            offer_cost=offer_cost,
            budget_limit=budget_limit,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    sess["raw_df"] = df
    sess["scored"] = scored
    return _serialize_result(scored)


@app.post("/api/score-raw")
def score_raw_tables(
    cohort_file: UploadFile = File(...),
    members_file: UploadFile = File(...),
    tx_file: UploadFile = File(...),
    logs_file: UploadFile = File(...),
    cutoff_date: str = Form(...),
    ltv_months: float = Form(3.0),
    success_rate: float = Form(0.35),
    offer_cost: float = Form(30.0),
    budget_limit: Optional[float] = Form(None),
    sess: Dict[str, Any] = Depends(get_session),
):
    tmp_dir = tempfile.mkdtemp(prefix="raw_etl_")
    try:
        paths = {}
        for key, uf in [("cohort", cohort_file), ("members", members_file), ("tx", tx_file), ("logs", logs_file)]:
            dst = os.path.join(tmp_dir, f"{key}.parquet")
            with open(dst, "wb") as out_f:
                shutil.copyfileobj(uf.file, out_f)
            paths[key] = dst

        features_df = build_features_from_raw_parquet(
            cohort_path=paths["cohort"],
            members_path=paths["members"],
            tx_path=paths["tx"],
            logs_path=paths["logs"],
            cutoff_date=cutoff_date,
        )
        scored = engine.score_dataframe(
            features_df,
            ltv_months=ltv_months,
            success_rate=success_rate,
            offer_cost=offer_cost,
            budget_limit=budget_limit,
        )
        sess["raw_df"] = features_df
        sess["scored"] = scored
        return _serialize_result(scored)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Raw SQL pipeline failed: {e}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.get("/api/explain/{customer_id}")
def explain_customer(customer_id: str, sess: Dict[str, Any] = Depends(get_session)):
    if not sess.get("scored"):
        raise HTTPException(status_code=400, detail="No scored dataset available")
    try:
        return engine.explain_customer(sess["scored"], customer_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/api/inspect-custom-file")
def inspect_custom_file(file: UploadFile = File(...), sess: Dict[str, Any] = Depends(get_session)):
    df = _read_uploaded_table(file)
    sess["custom_upload_df"] = df
    return {
        "rows": len(df),
        "columns": df.columns.tolist(),
        "preview": df.head(5).fillna("").astype(str).to_dict(orient="records"),
    }


@app.post("/api/train-custom")
def train_custom(
    id_col: str = Form(...),
    target_col: str = Form(...),
    value_col: Optional[str] = Form(None),
    time_col: Optional[str] = Form(None),
    model_name: Optional[str] = Form(None),
    save_model: bool = Form(True),
    ltv_months: float = Form(3.0),
    success_rate: float = Form(0.35),
    offer_cost: float = Form(30.0),
    budget_limit: Optional[float] = Form(None),
    sess: Dict[str, Any] = Depends(get_session),
):
    df = sess.get("custom_upload_df")
    if df is None:
        raise HTTPException(status_code=400, detail="Please upload a dataset first")
    try:
        res = engine.fit_custom_company_dataset(
            df=df,
            id_col=id_col,
            target_col=target_col,
            value_col=value_col or None,
            time_col=time_col or None,
            model_name=model_name or None,
            save_model=save_model,
        )
        scored = engine.score_dataframe(
            res["eval_df"],
            ltv_months=ltv_months,
            success_rate=success_rate,
            offer_cost=offer_cost,
            budget_limit=budget_limit,
        )
        sess["raw_df"] = res["eval_df"]
        sess["scored"] = scored
        return {
            "metrics": res["metrics"],
            "saved_model": res.get("saved_model"),
            "active_model": engine.get_active_model_info(),
            "custom_models": engine.list_saved_custom_models(),
            "data": _serialize_result(scored),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Training failed: {e}")


@app.get("/api/custom-models")
def list_custom_models(sess: Dict[str, Any] = Depends(get_session)):
    return {
        "active_model": engine.get_active_model_info(),
        "custom_models": engine.list_saved_custom_models(),
    }


@app.post("/api/custom-models/save")
def save_custom_model(payload: SaveCustomModelRequest, sess: Dict[str, Any] = Depends(get_session)):
    try:
        saved = engine.save_current_custom_model(payload.model_name)
        return {
            "saved_model": saved,
            "active_model": engine.get_active_model_info(),
            "custom_models": engine.list_saved_custom_models(),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/custom-models/import")
def import_custom_model(file: UploadFile = File(...), sess: Dict[str, Any] = Depends(get_session)):
    name = (file.filename or "").lower()
    if not name.endswith(".rtnmodel"):
        raise HTTPException(status_code=400, detail="يرجى رفع ملف بصيغة .rtnmodel فقط.")
    try:
        raw_bytes = file.file.read()
        imported = engine.import_custom_model_bytes(file.filename or "imported.rtnmodel", raw_bytes)
        return {
            "imported_model": imported,
            "active_model": engine.get_active_model_info(),
            "custom_models": engine.list_saved_custom_models(),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/custom-models/{slug}/activate")
def activate_custom_model(slug: str, sess: Dict[str, Any] = Depends(get_session)):
    try:
        info = engine.load_saved_custom_model(slug)
        sess["raw_df"] = None
        sess["scored"] = None
        return {
            "active_model": info,
            "custom_models": engine.list_saved_custom_models(),
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/custom-models/{slug}/download")
def download_custom_model(slug: str, sess: Dict[str, Any] = Depends(get_session)):
    try:
        bundle_path, _ = engine._safe_model_paths(slug)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not os.path.exists(bundle_path):
        raise HTTPException(status_code=404, detail="ملف النموذج غير موجود.")
    encoded_name = quote(f"{slug}.rtnmodel")
    return FileResponse(
        path=bundle_path,
        media_type="application/octet-stream",
        headers={"Content-Disposition": f"attachment; filename=\"custom_model.rtnmodel\"; filename*=UTF-8''{encoded_name}"},
    )


@app.delete("/api/custom-models/{slug}")
def delete_custom_model(slug: str, sess: Dict[str, Any] = Depends(get_session)):
    try:
        was_active = engine.custom_model_slug == slug
        deleted = engine.delete_saved_custom_model(slug)
        if not deleted:
            raise HTTPException(status_code=404, detail="النموذج غير موجود.")
        if was_active:
            sess["raw_df"] = None
            sess["scored"] = None
        return {
            "deleted": True,
            "active_model": engine.get_active_model_info(),
            "custom_models": engine.list_saved_custom_models(),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/export-csv")
def export_csv(only_targeted: bool = True, sess: Dict[str, Any] = Depends(get_session)):
    scored = sess.get("scored")
    if not scored:
        raise HTTPException(status_code=400, detail="No scored results to export")
    df = scored["full_scored_df"]
    if only_targeted:
        df = df[df["targeted"]]
    cols = [c for c in ["customer_id", "churn_prob", "monthly_val", "expected_net_roi", "targeted"] if c in df.columns]
    csv_bytes = df[cols].to_csv(index=False).encode("utf-8-sig")
    return StreamingResponse(
        io.BytesIO(csv_bytes),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=retention_action_plan.csv"},
    )
