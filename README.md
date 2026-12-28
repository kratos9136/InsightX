# InsightX — Autonomous AI Data Analyst

InsightX is a portfolio-grade Agentic AI Data Analyst built with LangGraph, Gemini / OpenAI, DuckDB, SQLite, Pandas, Scikit-learn, Plotly, Matplotlib, ReportLab, and Streamlit. Upload a CSV or Excel dataset, ask business questions in plain English, and watch a controlled multi-agent workflow plan the analysis, execute validated Pandas & read-only SQL tools, conditionally run Machine Learning, generate interactive visualizations, audit its own claims against source evidence, and export a polished PDF report.

---

## 1. Project Overview

Most "chat with your CSV" demos send a snippet of a file to an LLM and hope the model guesses accurate math. InsightX separates reasoning (LLM) from computation (Pandas, DuckDB/SQLite, Scikit-learn): the LLM plans the investigation, writes validated read-only SQL, and explains verified tool outputs in clear business language — never inventing totals when evidence is missing.

## 2. Real-World Business Problem

Business teams often spend hours switching between Excel, SQL dashboards, and Python notebooks to answer urgent questions such as:

> "Why did sales decrease in Maharashtra last month? Identify the major reasons and suggest three business improvements."

Manual workflows are slow, error-prone (for example, forgetting to check duplicate rows before reporting revenue), and hard to package into stakeholder-ready reports.

## 3. Project Objectives

- Automate schema inspection, data-quality scoring, and duplicate/missing/outlier detection.
- Route natural-language questions through a controlled multi-agent LangGraph workflow.
- Execute deterministic Pandas tools and strictly read-only SQL instead of unsafe arbitrary Python `exec()`.
- Apply Scikit-learn ML only when a question genuinely calls for anomaly detection, forecasting, or predictive driver analysis.
- Audit claims against tool evidence and require human-in-the-loop approval before modifying data or exporting reports.
- Generate downloadable, chart-embedded PDF reports automatically.

## 4. Key Features

- 10-Section Streamlit Workspace: Home Dashboard, Upload Dataset, Dataset Overview, Ask AI Analyst, Data Quality Analysis, Business Insights, ML Predictions, Visualizations, Download Reports, and Analysis History.
- Provider-Agnostic LLM Layer: Switch between Google Gemini (`google-genai`) and OpenAI (`openai`) using `.env`.
- Natural Language → Read-Only SQL: In-memory DuckDB (with `enable_external_access = false`) and SQLite, guarded by a strict read-only validator with 1 automatic SQL self-correction retry.
- Conditional ML Routing: Invokes `IsolationForest`, `LinearRegression`/`Ridge` forecasting, or `RandomForestRegressor` driver importance only when required.
- Interactive + Static Charts: Plotly figures in the UI and Matplotlib PNG charts embedded into ReportLab PDFs.
- Validation & Observability: Every response displays a verification status banner, audit checks, executed SQL, evidence tables, and an agent-by-agent execution log with latency.
- Human-in-the-Loop Approvals: Explicit review & approval before cleaning/deduplicating the working dataset or exporting a PDF report.

## 5. Technology Stack

| Layer | Technology |
| --- | --- |
| Language | Python 3.12+ (tested on Python 3.14.7 on Windows) |
| Agent Orchestration | LangGraph |
| LLM Providers | Google Gemini (`google-genai`) / OpenAI (`openai`) |
| Data Analysis | Pandas, NumPy |
| Analytical SQL | DuckDB (primary), SQLite (secondary) |
| Machine Learning | Scikit-learn (`<1.10.0` pinned for Windows compatibility) |
| Visualization | Plotly (interactive UI), Matplotlib (PDF charts) |
| PDF Reports | ReportLab |
| Frontend | Streamlit |
| Configuration | `python-dotenv` |
| Testing | Pytest |
| Deployment | Docker (`Dockerfile` included) / Streamlit Community Cloud |

## 6. System Architecture

```mermaid
flowchart TB
    User["Business User (Browser)"] --> UI["Streamlit App (app.py - 10 Sections)"]
    UI --> Loader["Validated Data Loader (CSV / XLSX)"]
    UI --> Graph["LangGraph Workflow (analyst_graph.py)"]
    UI --> HITL["Human-in-the-Loop Approvals<br/>(Data Cleaning & PDF Export)"]

    subgraph Core["Tools & Services Layer (UI-Independent)"]
        DQ["data_quality.py"]
        PD["pandas_tools.py"]
        SQL["sql_tools.py + database.py<br/>(DuckDB / SQLite Read-Only)"]
        ML["ml_tools.py (Scikit-learn)"]
        CH["chart_tools.py (Plotly + Matplotlib)"]
        PDF["report_tools.py (ReportLab)"]
        LLM["llm_service.py (Gemini / OpenAI + Retries)"]
    end

    Graph --> Core
    Loader --> DQ
    HITL --> PDF
```

## 7. Agent Workflow Diagram

```mermaid
flowchart LR
    START([User Question]) --> DU["Data Understanding Agent"]
    DU --> SUP["Supervisor Agent<br/>(Plan + needs_ml)"]
    SUP --> DA["Data Analysis Agent<br/>(Pandas + DuckDB SQL)"]
    DA --> ROUTE{"needs_ml?"}
    ROUTE -- "True" --> ML["ML Agent<br/>(IsolationForest / Forecast / RF)"]
    ROUTE -- "False" --> VIZ["Visualization Agent"]
    ML --> VIZ
    VIZ --> SYN["Business Synthesizer"]
    SYN --> VAL["Validation Agent"]
    VAL --> END([Answer + Charts + Audit + Log])
```

## 8. Project Folder Structure

```text
AI-Project1/
├── frontend/
│   ├── app.py                     # 10-page Streamlit interface
│   └── assets/
│       └── favicon.png            # Browser tab favicon & sidebar logo
│
├── backend/
│   ├── __init__.py
│   ├── agents/                    # 7 specialized LangGraph agent nodes
│   │   ├── data_understanding.py
│   │   ├── supervisor.py
│   │   ├── data_analysis.py
│   │   ├── ml_agent.py
│   │   ├── visualization.py
│   │   ├── validation.py
│   │   └── report_agent.py
│   ├── tools/                     # Deterministic UI-independent tools
│   │   ├── data_loader.py
│   │   ├── data_quality.py
│   │   ├── pandas_tools.py
│   │   ├── sql_tools.py
│   │   ├── ml_tools.py
│   │   ├── chart_tools.py
│   │   └── report_tools.py
│   ├── workflows/                 # Shared AnalystState & compiled graph
│   │   ├── state.py
│   │   └── analyst_graph.py
│   ├── services/                  # LLM gateway & DuckDB/SQLite runners
│   │   ├── llm_service.py
│   │   └── database.py
│   └── utils/                     # Env config & structured logger
│       ├── config.py
│       └── logger.py
│
├── tests/                         # Pytest suite (29 tests)
│   ├── test_data_loader.py
│   ├── test_analysis.py
│   ├── test_sql.py
│   └── test_workflow.py
│
├── sample_data/
│   └── sales_data.csv             # 54-row multi-state demo dataset
├── reports/                       # Saved PDF reports (git-ignored)
├── pytest.ini
├── requirements.txt
├── .env.example
├── .gitignore
├── Dockerfile
├── .dockerignore
└── README.md
```

## 9. Installation Instructions

```bash
# Clone the repository and enter the project folder
git clone <your-repo-url>
cd AI-Project1

# Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## 10. Environment Variable Configuration

Copy `.env.example` to `.env` and add your API key (never commit `.env`):

```env
APP_ENV=development
MAX_UPLOAD_SIZE_MB=25
LOG_LEVEL=INFO

# Choose: gemini | openai
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4o-mini
LLM_TEMPERATURE=0.2
```

## 11. How to Run the Project

```bash
# Run the Streamlit app
streamlit run frontend/app.py

# Run the automated test suite
pytest -v
```

### Run with Docker

```bash
docker build -t insightx .
docker run -p 8501:8501 --env-file .env insightx
```

## 12. Example Questions Users Can Ask

- "Why did sales decrease in Maharashtra last month? Identify the major reasons and suggest three business improvements."
- "Which state and product category generated the highest total profit?"
- "Detect unusual or anomalous orders in this dataset and explain why they stand out."
- "Forecast future revenue trend and explain model metrics and limitations."
- "Which features are most strongly associated with revenue?"

## 13. Screenshots

> Add screenshots from your running local app here before publishing to GitHub.

- `docs/screenshots/home_dashboard.png` — Placeholder: Home Dashboard
- `docs/screenshots/ask_ai_analyst.png` — Placeholder: Ask AI Analyst with LangGraph execution trace
- `docs/screenshots/data_quality.png` — Placeholder: Data Quality Analysis & HITL approval
- `docs/screenshots/ml_predictions.png` — Placeholder: ML Predictions & Plotly charts

## 14. Sample Input and Output (`sample_data/sales_data.csv`)

- Input: `sales_data.csv` — 54 rows × 14 columns across 5 Indian states (`Sep–Nov 2026`), intentionally containing 2 missing cells (`sales_channel`, `customer_segment`), 1 exact duplicate row (`ORD-1041`), and steeper November discounts in Maharashtra.
- Data Quality Output: Score 86.8/100 (`B (Good)`), detected `order_date` as datetime, flagged 6 IQR outliers in `discount_pct` (`>12.50%`).
- Verified Multi-Agent Output for "Why did sales decrease in Maharashtra last month?":
  - Supervisor planned `intent=driver_analysis`, `filter=state=Maharashtra`, and skipped ML (`needs_ml=False`).
  - Raw Oct → Nov drop: 532,740.00 → 242,612.00 (-54.46%); deduplicated drop: 532,740.00 → 201,812.00 (-62.12%).
  - Drivers identified: Electronics down 65.30%, Online channel down 66.18%, Nagpur down 63.04%, Pune down 62.54%, average discount jumped 5.67% → 15.71%, and mean units sold fell 24.67 → 9.57.

## 15. Explanation of Agent Roles

| Agent / Node | Responsibility |
| --- | --- |
| Data Understanding Agent | Profiles schema, semantic roles, date columns, missingness, duplicates, and quality score. |
| Supervisor Agent | Converts the user question into a validated JSON plan and decides whether ML is needed. |
| Data Analysis Agent | Runs predefined Pandas tools and read-only DuckDB SQL with 1 auto-correction retry. |
| Machine Learning Agent | Runs conditionally for anomaly detection, forecasting, or driver importance. |
| Visualization Agent | Produces interactive Plotly charts and static Matplotlib PNGs for PDF embedding. |
| Business Synthesizer | Turns verified tool evidence into structured, plain-English findings and recommendations. |
| Validation Agent | Spot-checks cited numbers, duplicate caveats, SQL status, and ML limitations. |
| Report Generation Agent | Compiles approved analyses into a downloadable ReportLab PDF. |

## 16. ML Models and Evaluation Metrics Used

Results verified on `sample_data/sales_data.csv` (`54` rows):

- Anomaly Detection — `IsolationForest`: Unsupervised (`SimpleImputer` + `StandardScaler` + `IsolationForest`), flagged 6 / 54 rows (11.11%) with z-score feature explanations. No ground-truth accuracy metric applies to unsupervised detection.
- Forecasting — `LinearRegression` vs. `Ridge`: Weekly aggregation (13 periods, chronological holdout `train=10, test=3`), selected `LinearRegression` (`downward`, slope `-4,568.52/week`, `MAE=36,154.49`, `RMSE=39,507.47`, `R²=-0.232`). Explicitly flags small-sample limitations.
- Driver Importance — `RandomForestRegressor` Pipeline: One-hot encoding + imputation, excludes leakage peers (`cost`/`profit`), achieved test `MAE=10,794.53`, `R²=0.745` (`train=40, test=14`), top drivers: `unit_price` (32.2%), `discount_pct` (25.5%), `units_sold` (8.5%).

## 17. Security and Reliability Considerations

- No arbitrary LLM Python execution: All analytics use predefined, type-checked Pandas tools instead of `exec()` / `eval()`.
- Strict read-only SQL: Allows only single `SELECT`/`WITH` statements; blocks DDL/DML (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `COPY`, `ATTACH`), SQL comments, multi-statement `;`, and direct file references (`'secret.csv'`), plus DuckDB `enable_external_access = false`.
- Upload & path safety: Enforces `.csv`/`.xlsx` allowlist, max upload size (`MAX_UPLOAD_SIZE_MB`), and strict directory containment for `sample_data/` and `reports/`.
- Secret protection: API keys live only in `.env` (git-ignored) and are never logged or returned in error messages.
- Graceful fallback & retries: Transient LLM errors retry with backoff; SQL errors retry once with the error fed back; invalid supervisor JSON falls back to a deterministic planner.

## 18. Limitations

- Demo dataset (`sales_data.csv`) is intentionally small (54 rows, 3 months), so forecasting and Random Forest metrics are directional only.
- Single-dataset workflow per active session (multi-dataset joins are planned as a future enhancement).
- Linear forecasting does not model seasonality, holidays, or promotions.
- Numeric grounding validation uses regex/tolerance matching rather than formal symbolic proof.
- Session state is in-memory (closing the browser session clears session history, except PDFs saved to `reports/`).

## 19. Future Enhancements

- Optional FastAPI REST backend exposing the reusable `tools/` and `workflows/` modules.
- Persistent database storage (PostgreSQL/SQLite) for analysis history across restarts.
- Multi-dataset uploads and automatic foreign-key join discovery.
- Seasonal time-series models (e.g., SARIMAX/Prophet) when longer historical datasets are uploaded.
- Optional RAG over internal business glossaries/KPI definitions.

## 20. Author and Contact

- Author: Kaushik (update with your full name)
- GitHub: `<your-github-profile-url>`
- LinkedIn: `<your-linkedin-profile-url>`
- Email: `<your-email>`
