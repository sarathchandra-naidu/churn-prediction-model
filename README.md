# Customer Churn Prediction System

End-to-end ML project on the Telco Customer Churn dataset (7,043 customers, 26.5% churn).

## Pipeline
EDA -> cleaning -> feature engineering -> Logistic Regression / Random Forest / XGBoost
-> 5-fold stratified CV -> RandomizedSearchCV -> Precision, Recall, F1, ROC-AUC -> FastAPI + Streamlit

## Run
```bash
pip install -r requirements.txt
python eda.py                  # plots -> outputs/
python train.py                # trains, tunes, saves models/churn_model.joblib (~2 min)
uvicorn api:app --reload       # API docs: http://127.0.0.1:8000/docs
streamlit run app.py           # UI: http://localhost:8501
```

## Results (held-out test set, threshold 0.5)
| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.508 | 0.800 | 0.621 | 0.849 |
| Random Forest | 0.523 | 0.797 | 0.631 | 0.846 |
| XGBoost | 0.509 | 0.791 | 0.619 | 0.847 |

## Structure
```
data/Telco-Customer-Churn.csv   eda.py   train.py   api.py   app.py
models/   outputs/   requirements.txt
```
"# churn-prediction-model" 
