from pathlib import Path
import json, joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from generate_dataset import generate_dataset
from features import extract_features

def train_leaf():
    if not list(Path("data/synthetic").glob("*/*.jpg")): generate_dataset()
    X=[]; y=[]
    for folder in sorted(Path("data/synthetic").iterdir()):
        if folder.is_dir():
            for path in folder.glob("*.jpg"):
                X.append(extract_features(Image.open(path))); y.append(folder.name.replace("_"," "))
    X=np.asarray(X); y=np.asarray(y)
    xa,xb,ya,yb=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    model=ExtraTreesClassifier(n_estimators=280,max_features="sqrt",class_weight="balanced",random_state=42,n_jobs=-1)
    model.fit(xa,ya); pred=model.predict(xb)
    Path("models").mkdir(exist_ok=True); Path("outputs").mkdir(exist_ok=True)
    joblib.dump(model,"models/leaf_disease_model.joblib")
    Path("outputs/leaf_model_report.txt").write_text(
        "SYNTHETIC TEST SET ONLY — not real-world accuracy\n"+classification_report(yb,pred,zero_division=0))
    return {"synthetic_test_accuracy":round(float(accuracy_score(yb,pred)),4),"training_images":len(ya),"test_images":len(yb)}

def train_irrigation():
    rng=np.random.default_rng(42); n=6000
    soil=rng.uniform(5,95,n); temp=rng.uniform(15,44,n); humidity=rng.uniform(20,96,n)
    rain=rng.uniform(0,30,n); stage=rng.uniform(0,1,n)
    labels=((soil<37)&(rain<4)&((temp>25)|(humidity<48))).astype(int)
    X=np.c_[soil,temp,humidity,rain,stage]
    xa,xb,ya,yb=train_test_split(X,labels,test_size=.2,random_state=42,stratify=labels)
    model=RandomForestClassifier(n_estimators=220,max_depth=12,class_weight="balanced",random_state=42,n_jobs=-1)
    model.fit(xa,ya); pred=model.predict(xb)
    joblib.dump(model,"models/irrigation_model.joblib")
    Path("outputs/irrigation_model_report.txt").write_text(
        "SYNTHETIC SENSOR TEST SET ONLY — not a field-validated irrigation policy\n"+classification_report(yb,pred,zero_division=0))
    return {"synthetic_test_accuracy":round(float(accuracy_score(yb,pred)),4),"synthetic_sensor_rows":n}

if __name__=="__main__":
    result={"leaf_disease_model":train_leaf(),"irrigation_model":train_irrigation()}
    Path("models/model_info.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
