@echo off
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (echo Python 3.10 or 3.11 is required. Install it and enable Add Python to PATH.& pause & exit /b 1)
if not exist .venv python -m venv .venv
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
if not exist models\leaf_disease_model.joblib (
  echo Training included ML models for first launch...
  python train_models.py
  if errorlevel 1 (echo Model training failed.& pause & exit /b 1)
)
streamlit run app.py
pause
