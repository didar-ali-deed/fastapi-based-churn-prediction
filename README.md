# FastAPI Customer Churn Prediction Demo

A small end-to-end machine-learning deployment example using a **synthetic customer dataset**, a Scikit-learn Random Forest pipeline, a FastAPI prediction service, and a Streamlit interface.

The project demonstrates the mechanics of generating data, fitting a preprocessing/model pipeline, serializing the fitted pipeline, loading it in an API, validating prediction requests, and consuming the API from a separate UI.

> **Critical data limitation:** The included generator creates artificial customer records and a churn label from a hand-written probability formula. The reported metrics measure how well the model learns that synthetic rule. They are not evidence of real telecom churn performance and must not be presented as results on real customers.

## What is included

- Synthetic data generator with a fixed random seed.
- Random Forest classifier with a Scikit-learn preprocessing pipeline.
- Standard scaling for numeric fields and one-hot encoding for categorical fields.
- Stratified train/test split.
- Saved model artifact and JSON evaluation metrics.
- FastAPI endpoints for health, model information, single predictions, and batch predictions.
- Pydantic request validation.
- Streamlit interface for single-customer scoring, model metrics, and session-level prediction history.
- Pytest API tests.

## Technology stack

| Layer | Technology |
|---|---|
| Language | Python |
| Data handling | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Model persistence | Joblib |
| API | FastAPI, Uvicorn |
| Request validation | Pydantic |
| UI | Streamlit, Plotly |
| Tests | Pytest |

## Synthetic dataset

The script `training/generate_data.py` creates **4,000 synthetic rows** with these features:

| Feature | Type | Description |
|---|---|---|
| `age` | Numeric | Generated age |
| `tenure_months` | Numeric | Generated customer tenure |
| `monthly_charges` | Numeric | Generated monthly charge |
| `contract` | Categorical | Month-to-month, one-year, or two-year |
| `internet_service` | Categorical | DSL, fiber optic, or no internet service |
| `support_calls` | Numeric | Generated number of support calls |
| `paperless_billing` | Categorical | Yes / No |
| `payment_method` | Categorical | Electronic check, credit card, bank transfer, or mailed check |
| `churn` | Binary target | Generated from a logistic probability formula in the generator |

The churn label is constructed using the same generated customer variables (including contract type, tenure, charges, support calls, service type, billing, payment method, and age). Consequently, the model is learning a simulated relationship designed by the generator rather than discovering patterns in observed customer behavior.

## Project structure

```text
.
├── backend/
│   ├── main.py              # FastAPI application and endpoints
│   ├── model_loader.py      # Loads model and evaluation metrics
│   ├── predict.py           # Single-customer prediction helper
│   └── schemas.py           # Pydantic request/response schemas
├── data/
│   └── customer_churn.csv   # Generated synthetic data
├── frontend/
│   └── app.py               # Streamlit interface
├── models/
│   ├── churn_pipeline.joblib
│   └── metrics.json
├── training/
│   ├── generate_data.py
│   └── train_model.py
├── tests/
│   └── test_api.py
├── pytest.ini
└── requirements.txt
```

Generated data and model artifacts may need to be recreated after cloning, depending on what is included in the current branch.

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/didar-ali-deed/fastapi-based-churn-prediction.git
cd fastapi-based-churn-prediction
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Generate data and train the model

Run these commands from the repository root:

```bash
python training/generate_data.py
python training/train_model.py
```

The generator writes `data/customer_churn.csv`. The training script fits preprocessing and the Random Forest on the training split, then writes:

- `models/churn_pipeline.joblib` — fitted preprocessing and classification pipeline.
- `models/metrics.json` — accuracy, precision, recall, F1-score, and ROC-AUC from the synthetic holdout split.

Run data generation and training before starting the API, because the API loads these artifacts during application startup.

## Start the FastAPI service

```bash
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | API welcome/status response |
| `GET` | `/health` | Service and model-loaded status |
| `GET` | `/model/info` | Model metadata, feature list, and stored metrics |
| `POST` | `/predict` | Predict one customer record |
| `POST` | `/predict/batch` | Predict up to 100 customer records |

Interactive API documentation: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

### Single prediction example

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 28,
    "tenure_months": 12,
    "monthly_charges": 75.5,
    "contract": "Month-to-month",
    "internet_service": "Fiber optic",
    "support_calls": 3,
    "paperless_billing": "Yes",
    "payment_method": "Electronic check"
  }'
```

The response includes a numeric prediction, a churn label, a churn score, and a status field. See the generated OpenAPI schema for the exact response definition.

### Batch prediction example

```bash
curl -X POST http://127.0.0.1:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{
    "customers": [
      {
        "age": 28,
        "tenure_months": 12,
        "monthly_charges": 75.5,
        "contract": "Month-to-month",
        "internet_service": "Fiber optic",
        "support_calls": 3,
        "paperless_billing": "Yes",
        "payment_method": "Electronic check"
      }
    ]
  }'
```

Batch requests accept between 1 and 100 customer objects.

## Start the Streamlit interface

Open a second terminal, activate the same virtual environment, then run:

```bash
streamlit run frontend/app.py
```

By default, the UI calls the API at `http://127.0.0.1:8000`. Set the `API_URL` environment variable if the API is running elsewhere.

The interface includes a prediction form, a model-metrics dashboard, and a session-local prediction history export. The interface's low/medium/high presentation bands are display categories defined in the UI; they are not clinically or commercially validated business thresholds.

## Tests

With the dependencies installed:

```bash
python -m pytest -v
```

The test suite covers API behavior such as root and health responses, model information, single and batch predictions, and request validation. Re-run the tests locally to confirm the current repository state.

## Interpretation and limitations

- The training data is synthetic and generated from an explicit formula. It is useful for testing the software pipeline, not measuring customer churn in the real world.
- A random train/test split of generated records does not provide external validation.
- The model's probability score is a score derived from the fitted classifier; it should not be assumed to be calibrated for real customer populations.
- Feature relationships are partly specified by the generator, so model explanations primarily describe the simulated formula.
- The UI's risk bands are presentation logic, not a validated retention strategy.
- Do not use this demo to make automated decisions about actual customers or to claim realized retention savings.

For a project built on an observed public customer dataset with a separate held-out evaluation, see the related [customer-churn-prediction-ml repository](https://github.com/didar-ali-deed/customer-churn-prediction-ml).

## Author

**Didar Ali** · [GitHub](https://github.com/didar-ali-deed) · [LinkedIn](https://www.linkedin.com/in/didar-ali-deed/) · [Portfolio](https://didar-ali.vercel.app)

## License

See the repository's `LICENSE` file for reuse and redistribution terms.
