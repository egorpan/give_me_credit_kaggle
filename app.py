from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from catboost import CatBoostClassifier
import pandas as pd
import numpy as np
import traceback

app = FastAPI(
    title="Credit Scoring API",
    description="Сервис для оценки вероятности просрочки по кредиту"
)

# Загружаем модель
try:
    model = CatBoostClassifier()
    model.load_model(fname='give_credit.cbm')
    print("--- МОДЕЛЬ УСПЕШНО ЗАГРУЖЕНА ---")
except Exception as e:
    print(f"--- ОШИБКА ЗАГРУЗКИ МОДЕЛИ: {e} ---")

class BorrowerData(BaseModel):
    RevolvingUtilizationOfUnsecuredLines: float
    age: int
    NumberOfTime30_59DaysPastDueNotWorse: int
    DebtRatio: float
    MonthlyIncome: float
    NumberOfOpenCreditLinesAndLoans: int
    NumberOfTimes90DaysLate: int
    NumberRealEstateLoansOrLines: int
    NumberOfTime60_89DaysPastDueNotWorse: int
    NumberOfDependents: float

@app.post("/predict")
def predict_credit_risk(data: BorrowerData):
    input_dict = {
        'RevolvingUtilizationOfUnsecuredLines': [data.RevolvingUtilizationOfUnsecuredLines],
        'age': [data.age],
        'NumberOfTime30-59DaysPastDueNotWorse': [data.NumberOfTime30_59DaysPastDueNotWorse], # Сюда поставили дефис
        'DebtRatio': [data.DebtRatio],
        'MonthlyIncome': [data.MonthlyIncome],
        'NumberOfOpenCreditLinesAndLoans': [data.NumberOfOpenCreditLinesAndLoans],
        'NumberOfTimes90DaysLate': [data.NumberOfTimes90DaysLate],
        'NumberRealEstateLoansOrLines': [data.NumberRealEstateLoansOrLines],
        'NumberOfTime60-89DaysPastDueNotWorse': [data.NumberOfTime60_89DaysPastDueNotWorse], # И сюда поставили дефис
        'NumberOfDependents': [data.NumberOfDependents]
    }
        
    input_df = pd.DataFrame(input_dict)
        
    prediction_proba = model.predict_proba(input_df)[0][1]
        
    decision = "Reject" if prediction_proba > 0.10 else "Approve"
        
    return {
        "default_probability": round(float(prediction_proba), 4),
        "decision": decision
    }