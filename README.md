# Intelligent Sprinkler — Complete AI Application

## Included
- Streamlit dashboard with sidebar navigation
- Pre-trained tomato leaf image classifier (`models/leaf_disease_model.joblib`)
- Upload JPG/JPEG/PNG images and get an immediate prediction
- Class probabilities, confidence, demo health score, approximate visible affected-area percentage and cautious treatment guidance
- Irrigation decision-support model using sensor inputs
- Prediction history, CSV export and model evaluation report
- Synthetic dataset generator and model retraining script

## Run on Windows
1. Extract the ZIP.
2. Install Python 3.10 or 3.11 (enable "Add Python to PATH").
3. Double-click `START_APP.bat`.
4. Open http://localhost:8501 if the browser does not open.

## Manual setup
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Retrain models
```bash
python train_models.py
```

## Upload workflow
Open Plant Disease Detection → Upload a clear leaf photo → the application preprocesses
it, extracts image features and runs the included classifier → prediction and class scores
are displayed. The upload is not merely previewed. The app also estimates visible discoloured area with a colour heuristic and displays general treatment decision support.

## Important scientific limitation
The bundled models are trained on procedurally generated synthetic leaf images and synthetic
sensor scenarios. They are executable demo models, not validated disease diagnostics or
agronomic recommendations. A high confidence score does NOT imply field accuracy.
For real deployment, retrain and validate with representative, correctly labelled field
images from the target crop/region, calibrate sensors, and obtain agronomist review.
Do not automate pesticide application from this prototype.


## Affected-area percentage and pesticide guidance
The displayed percentage is a rough image-colour estimate of discoloured pixels within an estimated leaf mask. It is not a lab-confirmed infection percentage and can be wrong due to lighting, shadows, leaf age, camera angle or background. The treatment panel gives general disease-management direction only; it does not name or dose a pesticide. Confirm the disease and consult local agricultural extension guidance. Use only crop/disease-registered products and follow their labels, PPE, dose and pre-harvest interval. For suspected viral yellow leaf curl, pesticide does not cure the infected plant; vector management advice is needed.


## Severity levels
For a non-healthy predicted class, the app now reports severity from the estimated
visible affected area: Trace (<2%), Mild (2–<5%), Moderate (5–<15%),
Severe (15–<30%), and Very severe (30%+). If the leaf cannot be segmented,
the app reports that it cannot estimate severity rather than defaulting to Low.
Healthy predictions are reported separately. These are prototype image-screening
bands, not validated agronomic thresholds.
