from pathlib import Path
import joblib
import numpy as np
from PIL import Image
from features import extract_features

ROOT=Path(__file__).resolve().parent
MODEL=ROOT/"models"/"leaf_disease_model.joblib"

# Approximate image-based leaf/lesion area estimate.
# This is a visual heuristic, not a calibrated disease-severity measurement.

def estimate_affected_area(image):
    """
    Rough colour-based estimate of visibly abnormal pixels within the leaf.
    It is an image heuristic, not a biological lesion measurement.
    """
    im=image.convert("RGB").resize((320,320))
    a=np.asarray(im).astype(np.float32)/255.0
    r,g,b=a[:,:,0],a[:,:,1],a[:,:,2]
    mx=a.max(axis=2); mn=a.min(axis=2)
    sat=(mx-mn)/(mx+1e-6)

    # The synthetic and real leaf photos can contain green, yellow, brown and
    # dark tissue. Exclude pale/neutral backgrounds using brightness + saturation.
    leaf=(mx<0.82)&(sat>0.13)&((g>r*0.62)|(r>g*1.04)|(mx<0.34))
    leaf_count=int(leaf.sum())
    if leaf_count < 100:
        return {"affected_area_percent":None,
                "measurement_note":"Could not isolate a clear leaf area; try a close, evenly lit image with a plain background."}

    green=(g>r*0.92)&(g>b*0.90)&(g>0.16)
    brown=(r>g*1.08)&(r>b*1.05)&(g<0.68)&(r<0.78)
    dark=(mx<0.30)
    yellow=(r>0.38)&(g>0.36)&(b<0.40)&(r>g*0.88)
    pale=(mx>0.48)&(sat<0.30)&(g<0.78)
    abnormal=(brown|dark|yellow|pale)&leaf
    pct=100.0*int(abnormal.sum())/leaf_count
    return {"affected_area_percent":round(max(0.0,min(100.0,pct)),1),
            "measurement_note":"Approximate colour-based estimate of visibly abnormal pixels within the estimated leaf region. Shadows, veins, natural colour variation and lighting can affect this estimate."}

def pesticide_guidance(label, affected_pct):
    # General treatment category only. Never prescribe a product/active ingredient
    # from an unvalidated image prediction.
    if label=="Healthy":
        return {
            "action":"Do not spray pesticide based on this result.",
            "treatment_category":"No pesticide indicated by this screening result.",
            "reason":"No disease class was predicted. Continue routine monitoring."
        }
    if label in ("Early blight","Late blight","Leaf mold"):
        category="Potential fungal disease — confirm diagnosis before considering a locally registered fungicide."
    elif label=="Bacterial spot":
        category="Potential bacterial disease — fungicides may not control it; seek local agronomist advice on integrated management."
    elif label=="Yellow leaf curl":
        category="Possible viral disease — pesticides do not cure an infected plant; manage whitefly vectors only with locally approved integrated pest-management advice."
    else:
        category="Uncertain cause — obtain expert confirmation before treatment."
    if affected_pct is not None and affected_pct < 2:
        action="Very low estimated visible affected area. Isolate/mark the plant if practical, recheck it, and confirm the diagnosis before any spray."
    elif affected_pct is not None and affected_pct < 10:
        action="Low estimated visible affected area. Monitor nearby plants and confirm the disease before deciding on treatment."
    elif affected_pct is not None and affected_pct < 25:
        action="Moderate estimated visible affected area. Seek prompt local agronomist confirmation and follow an integrated disease-management plan."
    else:
        action="High estimated visible affected area or unreliable segmentation. Inspect the plant and surrounding crop promptly; confirm before treatment."
    return {"action":action,"treatment_category":category,
            "reason":"This is decision support, not a pesticide prescription. Use only products registered for the crop and disease in your location, strictly follow the product label, PPE, dose, pre-harvest interval and local regulations."}

def predict_leaf(image):
    if not MODEL.exists():
        raise FileNotFoundError("Model missing. Run python train_models.py")
    model=joblib.load(MODEL)
    x=extract_features(image).reshape(1,-1)
    probabilities=model.predict_proba(x)[0]
    idx=int(probabilities.argmax())
    label=str(model.classes_[idx]); score=float(probabilities[idx])
    area=estimate_affected_area(image)
    pct=area["affected_area_percent"]
    health=92 if label=="Healthy" else max(10,round(100-(pct if pct is not None else score*30)))
    if label=="Healthy":
        severity="No disease class predicted"
    elif pct is None:
        severity="Unable to estimate — manual inspection required"
    elif pct < 2:
        severity="Trace"
    elif pct < 5:
        severity="Mild"
    elif pct < 15:
        severity="Moderate"
    elif pct < 30:
        severity="Severe"
    else:
        severity="Very severe"
    return {
        "prediction":label,
        "confidence":score,
        "estimated_affected_area_percent":pct,
        "severity_screening":severity,
        "health_score_demo":health,
        "area_estimation_note":area["measurement_note"],
        "pesticide_guidance":pesticide_guidance(label,pct),
        "class_probabilities":{str(c):float(p) for c,p in zip(model.classes_,probabilities)},
        "disclaimer":"Synthetic-trained prototype. The disease label and affected-area estimate are not validated diagnoses. Do not spray solely from this output."
    }

def predict_irrigation(soil,temperature,humidity,rainfall,crop_stage):
    model=joblib.load(ROOT/"models"/"irrigation_model.joblib")
    p=float(model.predict_proba([[soil,temperature,humidity,rainfall,crop_stage]])[0][1])
    return {"irrigation_need_score":p,
            "demo_signal":"Review irrigation" if p>=.5 else "No immediate signal",
            "disclaimer":"Synthetic sensor model; verify with calibrated sensors and local agronomic advice."}
