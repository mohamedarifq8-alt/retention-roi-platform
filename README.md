# Retention ROI & Churn Intelligence Platform

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Production_API-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose_Ready-2496ED?logo=docker&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-Optuna_Tuned-9B59B6)
![CatBoost](https://img.shields.io/badge/CatBoost-Symmetric_Trees-FFCC00)
![DuckDB](https://img.shields.io/badge/DuckDB-Streaming_ETL-FFF000?logoColor=black)
![SHAP](https://img.shields.io/badge/Explainable_AI-SHAP-E74C3C)

An **end-to-end Tabular AI & Decision Intelligence Platform** for **Customer Churn Prediction**, **Probability Calibration**, **Explainable AI (SHAP)**, and **Financial Retention ROI Optimization**.

Instead of stopping at raw `0/1` predictions inside a notebook, this Dockerized **FastAPI** web application transforms multi-table behavioral logs into **budget-constrained, profit-maximizing retention action plans**—complete with live ROI simulation, per-customer risk explanations, data contracts, drift monitoring, and a plug-and-play **Custom Company Model Adapter** (`.rtnmodel`).

### Executive Highlights
* **Big-Data Streaming ETL:** Processed **392.1M+ daily user log rows** via **PyArrow + DuckDB** streaming with zero disk overflow (compressed to `1.9 GB` Parquet).
* **Calibrated Probabilities:** Reduced CatBoost calibration error in half (**Brier Score `0.1067` → `0.0536`**, **Log-Loss `0.3628` → `0.2031`**) on unseen future **Out-of-Time** data.
* **Measurable Financial Impact:** Generated **`+5,124,663` Net Profit** on March 2017 Out-of-Time test data—**`+77%` higher** than a naive `0.50` probability threshold (`+2,891,288`), while mass discounting lost **`-16,059,663`**.
* **Cross-Company Generalization:** Validated on a completely different industry dataset (**IBM Telco Customer Churn**, `7,043` customers) achieving **`0.8300` ROC-AUC** and **`0.2%` calibration gap** (`55.9%` predicted vs `55.7%` actual churn on the top 300 targeted customers).

---

## 1. The Business Problem: Why Most Churn Models Fail in Production

Acquiring a new customer is significantly more expensive than retaining an existing one, yet retention budgets are finite. Traditional machine learning churn projects frequently fail to deliver real business value due to five common pitfalls:

1. **The Accuracy Paradox:** In real subscription businesses where churn is `6%–9%`, a useless model that predicts *"no one will churn"* achieves `91%–94%` accuracy while catching **zero** churners.
2. **Uncalibrated Probabilities:** Applying class weighting (`scale_pos_weight`, `Balanced`) or `SMOTE` improves ranking but **severely inflates probabilities** (e.g., predicting **`27.94%`** average churn when reality is **`8.99%`**), ruining Expected Loss and ROI calculations.
3. **Profit-Blind Thresholding:** Sending discounts to everyone drains revenue, while a flat `0.50` cutoff ignores **customer subscription value (LTV)** and **monthly campaign budget caps**.
4. **Temporal Data Leakage & Black-Box Models:** Random splits and post-outcome features create inflated offline scores that collapse in production, and marketing teams refuse to act without knowing *why* a customer is at risk.
5. **Single-Company Lock-In:** Most pipelines are hard-coded to one schema and cannot be adapted quickly to another company's data.

---

## 2. How This Platform Solves It

| Layer | Engineering & Business Solution |
| :--- | :--- |
| **Point-in-Time Data Engineering** | Strict temporal cutoff filtering (`event_date <= prediction_time`) in **DuckDB SQL** with `CTEs`, `GROUP BY`, `Window Functions` (`ROW_NUMBER`, `LAG`, `ARG_MAX`), `LEFT JOIN` row-count gate checks, `NULLIF` division guards, and sentinel/anomaly cleaning (invalid ages `-7168..2016` and corrupt dates `19700101` / `20361015`). |
| **Calibrated Ensemble Modeling** | Simple `Logistic Regression` baseline benchmarked against **Optuna-tuned `LightGBM`** and **symmetric-tree `CatBoost`**, calibrated on an **isolated calibration split** (`Platt Scaling` / `Isotonic Regression`) to restore financially trustworthy probabilities. |
| **Financial ROI & Budget Optimizer** | Replaces the arbitrary `0.50` threshold with Expected Net Value optimization under a configurable budget cap, offer cost, retention success rate, and LTV horizon. |
| **Explainable AI (`SHAP`)** | Surfaces the exact drivers pushing each individual customer's risk up or down, automatically mapped to concrete operational playbooks (e.g., *urgent win-back call*, *auto-renew incentive*, *low-cost reactivation*). |
| **Production Governance** | Includes automated **Schema / Data Contracts** (`data_contract.json`), **PSI Data Drift Monitoring**, **A/B Test** statistical validation, and a **portable `.rtnmodel` library** for multi-company reuse. |

**Financial ROI Optimization Formula:**

$$\text{Expected Net ROI} = \big(P_{\text{calibrated}}(\text{churn}) \times \text{Success Rate} \times \text{Monthly Value} \times \text{Retention Months}\big) - \text{Offer Cost}$$

Customers are ranked by **highest Expected Net ROI** rather than raw probability alone—ensuring limited budgets target high-value savable accounts.

---

## 3. Datasets & Strict Validation Methodology

### Dataset A — Primary Production Training (`WSDM - KKBox Subscription Churn`)
Four large-scale relational tables mirroring enterprise subscription data:
* **`members_v3`:** `6,769,473` subscriber profiles (with real-world missingness and impossible ages).
* **`transactions` + `transactions_v2`:** `22,978,755` payment, plan, auto-renew, and cancellation records (including same-day multi-pack renewals preserved via aggregation instead of naive deduplication).
* **`user_logs`:** **`392,106,543` daily engagement rows** streamed directly from archive into `55,202,053` recent cohort rows (`1.9 GB` ZSTD Parquet).
* **Strict Out-of-Time (OOT) Temporal Split (51 clean features, zero row duplication):**
  * **February 2017 Cohort (`train`):** `992,931` users (`6.39%` churn), cutoff `2017-01-31` → split **`70% Train / 15% Validation / 15% Isolated Calibration`**.
  * **March 2017 Future Cohort (`train_v2` — OOT Test):** **`970,960` unseen future users** (`8.99%` churn), cutoff `2017-02-28`.

### Dataset B — Cross-Company Generalization Test (`IBM Telco Customer Churn`)
* **`7,043` telecom customers** (`26.54%` churn, `19` features) uploaded directly via **Tab 3 (Custom Company Adapter)** with zero manual preprocessing.
* Automatic detection and cleaning of blank numeric strings (`TotalCharges`), `Yes/No` target parsing, `70/15/15` Stratified Split, `LightGBM` training, and isolated `Isotonic` calibration.

---

## 4. Verified Accuracy, Calibration & Financial ROI Results

### Table 1 — Model & Calibration Benchmark (`KKBox` OOT March 2017, `970,960` customers)

| Model | OOT PR-AUC | OOT ROC-AUC | OOT Log-Loss | OOT Brier | Mean Pred % *(True = 8.99%)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Logistic Regression` *(Baseline)* | `0.5647` | `0.8295` | `0.2135` | `0.0561` | `6.70%` |
| `LightGBM` *(Unweighted)* | `0.5970` | `0.8611` | `0.2046` | `0.0540` | `6.59%` |
| `LightGBM` *(Optuna Tuned, Raw)* | `0.5996` | — | `0.2039` | `0.0539` | `6.54%` |
| `CatBoost` *(Balanced, Raw)* | `0.6009` | **`0.8638`** | `0.3628` | `0.1067` | `27.94%` *(inflated)* |
| `CatBoost` + *Isolated Platt Scaling* | `0.6009` | **`0.8638`** | `0.2032` | **`0.0536`** | `6.58%` |
| **`Calibrated Ensemble (50/50)`** | **`0.6015`** | — | **`0.2031`** | **`0.0536`** | `6.57%` |

> **Key Takeaway:** `Calibrated Ensemble` achieved **`6.7×` the random PR-AUC baseline (`0.0899`)** while cutting `CatBoost` Brier calibration error by **50%** (`0.1067` → `0.0536`).

### Table 2 — Financial ROI Optimization (`KKBox` OOT March 2017)
*Business parameters: Retention Horizon = `3 months`, Campaign Success Rate = `35%`, Offer Cost = `30` per targeted user.*

| Targeting Policy | Targeted Users | Churners Caught | Recall | Precision | Campaign Cost | **Net Profit (ROI)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Target Everyone *(No Model)* | `970,960` | `87,330` | `100.0%` | `9.0%` | `29,128,800` | **`-16,059,663`** |
| 2. Naive Threshold `>= 0.50` | `32,381` | `26,108` | `29.9%` | `80.6%` | `971,430` | `+2,891,288` |
| **3. Optimal ROI (`Expected Net ROI > 0`)** | **`90,522`** | **`51,548`** | **`59.0%`** | **`56.9%`** | **`2,715,660`** | **`+5,124,663`** *(+77%)* |
| 4. Budget Cap *(Top `30,000` by ROI)* | `30,000` | `23,658` | `27.1%` | `78.9%` | `900,000` | `+2,703,664` *(`3.0×` return)* |

### A/B Test Simulation & Data Drift Monitoring (`KKBox`)
* **Simulated A/B Test** (`90,522` eligible users split `50/50`):
  * **Control (No Offer, `45,338` users):** `43.14%` retention | `205.68` avg net value | `9,325,317.6` total
  * **Treatment (Targeted Offer, `45,184` users):** **`62.98%` retention** | **`262.13` avg net value** | **`11,843,996.4` total**
  * **Statistical Lift:** **`+19.84` percentage points** (`Z = 59.80`, `p < 0.0001`).
* **Data Contract & PSI Drift Monitoring (Feb → Mar):**
  * Schema check passed across all **`51` features** with **`0` null-spike alerts**.
  * Overall prediction stability: **`Predicted_Churn_Score PSI = 0.0151` (Stable)**; top behavioral signals (`last_is_auto_renew = 0.0001`, `last_is_cancel = 0.0001`) remained rock-solid.
  * Cumulative/calendar features (`tx_count_30d = 0.4758`, `avg_days_between_tx = 0.3617`, `total_paid_all = 0.2758`, `days_to_max_expire = 0.2173`) flagged expected month-over-month shift, triggering periodic recalibration recommendations.

### Table 3 — Cross-Company Validation (`IBM Telco Customer Churn`, `7,043` customers via Tab 3)

| Evaluation Scope | Metric / Check | Result | Benchmark / Ground Truth |
| :--- | :--- | :---: | :--- |
| Unseen Hold-out (`1,057` users) | `ROC-AUC` | **`0.8300`** | Inside top reference range (`0.82–0.85`) |
| Unseen Hold-out (`1,057` users) | `PR-AUC` / `Brier` | **`0.6183`** / **`0.1399`** | Strong precision-recall & calibration (`26.54%` base rate) |
| Top `300` Exported Action Plan | Avg Predicted vs Actual Churn | **`55.9%`** vs **`55.7%`** | `167/300` actual churners (**`0.2%` calibration gap**) |
| Top `300` (`Budget 4,500`, `Cost 15`) | Expected vs Realized Net Profit | **`10,230.89`** vs **`10,013.94`** | `96%` (`288/300`) high-risk `Month-to-month` contracts |

*Top risk drivers surfaced automatically for Telco (`Contract = Month-to-month`, short `tenure`, high `MonthlyCharges`, missing `TechSupport` & `OnlineSecurity`) match established telecom domain findings.*

---

## 5. Interactive Platform Capabilities (4-Tab Web UI)

The web interface is clean, RTL Arabic-ready, session-authenticated, and **white-labeled** for enterprise demos:

1. **Tab 1 — Executive Dashboard & ROI Simulator:** Live KPI cards, interactive sliders (monthly budget cap, offer cost, retention success rate, LTV months), priority bar chart, searchable action table, per-customer risk factor modal with operational playbooks, and one-click `retention_action_plan.csv` export.
2. **Tab 2 — Score New Data (Production Inference):** Upload a prepared `.csv`/`.parquet` file matching the active model (works seamlessly for both core production weights and any saved custom model with its remembered `ID` and `Value` columns), or upload the 4 raw `.parquet` tables with an evaluation cutoff date for automated Point-in-Time SQL feature generation.
3. **Tab 3 — Custom Company Model Adapter:** Upload any company's customer churn dataset (telecom, SaaS, banking, e-commerce), map `ID`, `Target`, `Monthly Value`, and optional `Date` (triggers strict `Time-Based Split`), train & calibrate a dedicated model, and auto-save it as a portable `.rtnmodel` file.
4. **Tab 4 — Model Weights & `.rtnmodel` Library:** Health check for core production artifacts (`model_artifacts/`), one-click switch back to `LIVE`, and full management of saved custom models (**Activate without retraining**, **Download**, **Import on another machine**, **Delete**).

### Operating Modes
* **`LIVE PRODUCTION MODEL`:** Automatically enabled when core artifacts are present in `model_artifacts/`.
* **`CUSTOM`:** Active after training a custom dataset (Tab 3) or activating any saved `.rtnmodel` bundle (Tab 4).
* **`DEMO MODE`:** Safe fallback demo mode if production artifacts are removed.

---

## 6. Project Structure

```text
retention_roi_app/
├── app.py                # FastAPI server (session auth, REST endpoints, UI serving)
├── engine.py             # Point-in-Time SQL ETL, inference, calibration, ROI & .rtnmodel engine
├── templates/
│   └── index.html        # Interactive white-labeled RTL web dashboard
├── model_artifacts/      # Pre-trained calibrated production ensemble & data contract
├── custom_models/        # Persistent storage for user-trained .rtnmodel & .meta.json files
├── Dockerfile            # Production container image (python:3.11-slim + libgomp1)
├── docker-compose.yml    # One-command deployment with persistent volume mounts
├── .dockerignore
├── .gitignore
├── requirements.txt
└── run_app.bat           # Windows one-click launcher
```

---

## 7. Quick Start

### Option 1 — Docker Compose (Recommended)

```bash
git clone https://github.com/mohamedarifq8-alt/retention-roi-platform.git
cd retention-roi-platform
docker compose up --build
```

* Stop container: `docker compose down`
* Trained `.rtnmodel` bundles persist automatically in `./custom_models/` across restarts.

### Option 2 — Local Python (`venv`)

*(Python 3.10–3.12 recommended)*

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

*(On Windows, you can also double-click `run_app.bat` once `.venv` is created.)*

### URLs & Default Credentials
* **Web Dashboard:** `http://127.0.0.1:8000`
* **Interactive API Docs (`Swagger UI`):** `http://127.0.0.1:8000/docs`
* **Default Login:** `admin` / `retention2026` *(override securely via `APP_USER` and `APP_PASS` environment variables or a `.env` file).*

---

## 8. Keywords
`Customer Churn Prediction` · `Retention ROI Optimization` · `Tabular Machine Learning` · `Probability Calibration` · `Platt Scaling` · `Isotonic Regression` · `LightGBM` · `CatBoost` · `Optuna` · `Explainable AI` · `SHAP` · `DuckDB` · `PyArrow` · `Point-in-Time Feature Engineering` · `Data Leakage Prevention` · `Out-of-Time Validation` · `Data Contracts` · `PSI Data Drift Monitoring` · `A/B Testing` · `FastAPI` · `Docker` · `MLOps`

---

<details>
<summary><strong>ملخص سريع باللغة العربية (Arabic Overview)</strong></summary>

منصة متكاملة للتنبؤ بمغادرة العملاء وتعظيم العائد المالي (`ROI`) من ميزانية الاحتفاظ:
* **المشكلة:** نماذج التنبؤ التقليدية تقع في فخ `Accuracy` وتشوه الاحتمالات بسبب عدم التوازن، وتعتمد عتبة `0.50` بدون مراعاة قيمة العميل أو سقف الميزانية أو التسرب الزمني.
* **الحل:** خط هندسة ميزات زمني صارم بـ `DuckDB` و`PyArrow` (`392.1M` سجل يومي) + دمج `LightGBM` و`CatBoost` مع معايرة معزولة + محسّن ميزانية مالي + تفسير عوامل القرار الفردية بـ `SHAP` + واجهة `FastAPI` مع دعم **Docker** وتكييف أي شركة جديدة وحفظ نموذجها في ملف `.rtnmodel`.
* **أبرز النتائج المحققة:**
  * على اختبار المستقبل الحقيقي (`KKBox` مارس 2017 — `970,960` عميل): `PR-AUC = 0.6015`، خفض خطأ المعايرة `Brier` من `0.1067` إلى **`0.0536`**، وصافي ربح **`+5,124,663`** (`+77%` فوق العتبة `0.50`).
  * على شركة اتصالات مختلفة (`IBM Telco` — `7,043` عميل): **`ROC-AUC = 0.8300`**، `PR-AUC = 0.6183`، وتطابق معايرة مذهل في خطة الاستهداف (**`55.9%`** متوقع مقابل **`55.7%`** حقيقي).

</details>
