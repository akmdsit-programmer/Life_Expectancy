# Life Expectancy Prediction

[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-used-orange)](https://scikit-learn.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-used-green)](https://fastapi.tiangolo.com)
[![Docker](https://img.shields.io/badge/Docker-ready-blue)](https://docker.com)
[![MLflow](https://img.shields.io/badge/MLflow-tracking-blue)](https://mlflow.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

End-to-end Machine Learning project for predicting life expectancy based on demographic, economic, and health-related indicators across different countries and years.

---

## Tech Stack

| Category | Tools |
|----------|-------|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, CatBoost, XGBoost, LightGBM |
| Hyperparameter Optimization | Optuna |
| Explainability | SHAP |
| Experiment Tracking | MLflow |
| API | FastAPI |
| Testing | Pytest |
| Deployment | Docker |
| Version Control | Git, GitHub |

---

## Dataset

The dataset contains demographic, economic, and health-related indicators for different countries across multiple years.

### Features

| Feature | Description |
|---------|-------------|
| `Country` | Country name |
| `Year` | Year of observation |
| `Status` | Development status (Developing / Developed) |
| `Adult Mortality` | Adult mortality rate |
| `infant deaths` | Number of infant deaths |
| `Alcohol` | Alcohol consumption |
| `percentage expenditure` | Health expenditure as a percentage of GDP |
| `Hepatitis B` | Hepatitis B immunization coverage |
| `Measles` | Number of reported measles cases |
| `BMI` | Average Body Mass Index |
| `under-five deaths` | Number of deaths under age five |
| `Polio` | Polio immunization coverage |
| `Total expenditure` | Government health expenditure |
| `Diphtheria` | Diphtheria immunization coverage |
| `HIV/AIDS` | HIV/AIDS-related mortality |
| `GDP` | Gross Domestic Product per capita |
| `Population` | Population size |
| `thinness 1-19 years` | Prevalence of thinness among people aged 10–19 |
| `thinness 5-9 years` | Prevalence of thinness among children aged 5–9 |
| `Income composition of resources` | Human Development Index-related income composition indicator |
| `Schooling` | Average years of schooling |

### Target Variable

**`Life expectancy`** — expected average lifespan in years.

---

## Project Structure

```
.
├── src/              # ML pipeline
├── data/             # dataset
├── models/           # trained models
├── scripts/          # training scripts
├── api/              # FastAPI service
└── tests/            # automated tests
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Metrics

Final results of the best model on cross-validation (OOF) and held-out test set.

| Metric | Train | OOF | Test |
|--------|------:|----:|-----:|
| **RMSE** | 0.5522 | 1.9417 | 1.7003 |
| **MAE**  | 0.3928 | 1.2515 | 1.1253 |
| **R²**   | 0.9967 | 0.9589 | 0.9666 |

> **Train** — on the training set (used to control overfitting).
> **OOF** — out-of-fold predictions from cross-validation (honest estimate).
> **Test** — final evaluation on the held-out test set.

---

## API Example

**Request:**

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Year": 2015,
    "Status": "Developed",
    "Adult Mortality": 75,
    "infant deaths": 3,
    "Alcohol": 9.5,
    "percentage expenditure": 4500.0,
    "Hepatitis B": 95,
    "Measles": 10,
    "BMI": 25.5,
    "under-five deaths": 4,
    "Polio": 96,
    "Total expenditure": 8.5,
    "Diphtheria": 96,
    "HIV/AIDS": 0.1,
    "GDP": 35000.0,
    "Population": 5000000,
    "thinness 1-19 years": 1.2,
    "thinness 5-9 years": 1.0,
    "Income composition of resources": 0.9,
    "Schooling": 16.0
  }'
```

**Response:**

```json
{
  "prediction": 84.29647813321405
}
```

---

## Docker

Build and run:

```bash
docker compose up -d --build
```

API documentation:

```
http://127.0.0.1:8000/docs
```

---

## Testing

```bash
pytest tests/ -v
```

---

## Project Status

✅ Completed — model trained, API deployed, tests passing.

---

## License

MIT — see [LICENSE](LICENSE).

---

## Author

**akmdsit-programmer**

ML / AI Engineer