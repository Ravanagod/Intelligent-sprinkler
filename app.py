import streamlit as st
import pandas as pd
import numpy as np
import json, csv
from pathlib import Path
from PIL import Image
from predict import predict_leaf, predict_irrigation

st.set_page_config(page_title="Intelligent Sprinkler AI",page_icon="🌱",layout="wide")
ROOT=Path(__file__).resolve().parent
HISTORY=ROOT/"outputs"/"prediction_history.csv"
st.markdown("""
<style>
.main {background-color:#f7faf8}
[data-testid="stSidebar"] {background:#eaf3ed}
div[data-testid="stMetric"] {background:white;padding:14px;border-radius:12px;border:1px solid #e2ece5}
</style>
""",unsafe_allow_html=True)

with st.sidebar:
    st.title("🌱 Sprinkler AI")
    st.caption("Precision Agriculture • AI Command Center")
    page=st.radio("NAVIGATION",["Overview","Plant Disease Detection","Irrigation Advisor","Farm Monitor","Model & Reports"])
    st.divider()
    st.caption("Prototype • Hardware independent")

def history_add(row):
    HISTORY.parent.mkdir(exist_ok=True)
    df=pd.DataFrame([row])
    df.to_csv(HISTORY,mode="a",header=not HISTORY.exists(),index=False)

if page=="Overview":
    st.title("Intelligent Sprinkler Dashboard")
    st.write("AI-assisted crop screening and irrigation decision support.")
    h=pd.read_csv(HISTORY) if HISTORY.exists() else pd.DataFrame()
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Images analysed",len(h))
    c2.metric("Disease flags",int((h["prediction"]!="Healthy").sum()) if len(h) else 0)
    c3.metric("Model modules",2)
    c4.metric("Operating mode","Simulation")
    st.subheader("System modules")
    a,b,c=st.columns(3)
    a.markdown("### 🔬 Plant AI\nUpload leaf photos and receive model predictions.")
    b.markdown("### 💧 Irrigation AI\nEvaluate sensor readings and irrigation need.")
    c.markdown("### 🗺️ Farm Monitor\nReview simulated row-level crop status.")
    st.info("Choose a module from the left navigation. Models are included in this ZIP.")
    if len(h):
        st.subheader("Recent image predictions")
        st.dataframe(h.tail(8),use_container_width=True)

elif page=="Plant Disease Detection":
    st.title("Plant Disease Detection")
    st.write("Upload a plant-leaf image. The bundled ML model processes the image and returns a prediction.")
    uploaded=st.file_uploader("Upload leaf image",type=["jpg","jpeg","png"],accept_multiple_files=False)
    if uploaded:
        image=Image.open(uploaded).convert("RGB")
        left,right=st.columns([1,1.15])
        with left:
            st.image(image,caption="Uploaded image",use_container_width=True)
        with right:
            with st.spinner("Analysing image with the trained model..."):
                result=predict_leaf(image)
            st.subheader("AI prediction")
            st.metric("Predicted class",result["prediction"])
            st.metric("Model confidence",f'{result["confidence"]*100:.1f}%')
            st.metric("Illustrative health score",f'{result["health_score_demo"]}/100')
            st.write("**Disease severity:**",result["severity_screening"])
            if result["estimated_affected_area_percent"] is not None:
                st.metric("Estimated visibly affected leaf area", f'{result["estimated_affected_area_percent"]:.1f}%')
            else:
                st.info(result["area_estimation_note"])
            st.caption(result["area_estimation_note"])
            st.subheader("Treatment decision support")
            guidance=result["pesticide_guidance"]
            st.write("**Suggested action:**",guidance["action"])
            st.write("**Treatment category:**",guidance["treatment_category"])
            st.warning(guidance["reason"])
            st.warning(result["disclaimer"])
            st.bar_chart(pd.Series(result["class_probabilities"],name="Model score"))
            history_add({"filename":uploaded.name,"prediction":result["prediction"],
                         "confidence_percent":round(result["confidence"]*100,2),
                         "health_score_demo":result["health_score_demo"]})
            st.download_button("Download result JSON",json.dumps(result,indent=2),
                               file_name="plant_prediction.json",mime="application/json")
    else:
        st.info("Upload a clear, well-lit image of one leaf. Supported formats: JPG, JPEG, PNG.")
        st.caption("The model is trained on synthetic tomato-leaf images. Predictions on real photos may be inaccurate.")

elif page=="Irrigation Advisor":
    st.title("Smart Irrigation Advisor")
    st.write("Enter sensor readings to estimate irrigation need.")
    x1,x2,x3=st.columns(3)
    soil=x1.slider("Soil moisture (%)",0,100,35)
    temp=x2.slider("Temperature (°C)",10,50,30)
    humidity=x3.slider("Relative humidity (%)",10,100,50)
    x4,x5=st.columns(2)
    rain=x4.slider("Recent rainfall (mm)",0.0,50.0,1.0,.5)
    stage=x5.select_slider("Crop stage",["Seedling","Vegetative","Flowering","Fruiting"],value="Flowering")
    stage_value={"Seedling":.15,"Vegetative":.4,"Flowering":.7,"Fruiting":.95}[stage]
    if st.button("Predict irrigation need",type="primary"):
        result=predict_irrigation(soil,temp,humidity,rain,stage_value)
        st.metric("Irrigation need score",f'{result["irrigation_need_score"]*100:.1f}%')
        st.subheader(result["demo_signal"])
        st.warning(result["disclaimer"])
        st.caption("No physical pump, valve or sprinkler is controlled by this application.")

elif page=="Farm Monitor":
    st.title("Farm Health Monitor")
    st.write("Illustrative 6-row × 10-plant monitoring view. These are simulated inspection results, not live camera detections.")
    rng=np.random.default_rng(27)
    classes=["Healthy","Early blight","Late blight","Bacterial spot","Leaf mold","Yellow leaf curl"]
    probs=[.68,.09,.06,.07,.05,.05]
    field=np.array([[rng.choice(classes,p=probs) for _ in range(10)] for _ in range(6)])
    df=pd.DataFrame(field,index=[f"Row {i+1}" for i in range(6)],columns=[f"P{j+1}" for j in range(10)])
    st.dataframe(df,use_container_width=True)
    st.subheader("Simulated class distribution")
    st.bar_chart(pd.Series(field.ravel()).value_counts())
    st.caption("Connect a real camera/plant-location dataset to replace this simulation.")

elif page=="Model & Reports":
    st.title("Models, Evaluation & Prediction History")
    info=ROOT/"models"/"model_info.json"
    if info.exists(): st.json(json.loads(info.read_text()))
    for report in ["leaf_model_report.txt","irrigation_model_report.txt"]:
        p=ROOT/"outputs"/report
        if p.exists():
            with st.expander(report): st.text(p.read_text())
    if HISTORY.exists():
        hist=pd.read_csv(HISTORY)
        st.subheader("Uploaded image prediction history")
        st.dataframe(hist,use_container_width=True)
        st.download_button("Export history CSV",hist.to_csv(index=False),
                           file_name="sprinkler_prediction_history.csv",mime="text/csv")
    else: st.info("No uploaded-image predictions yet.")
    st.warning("Evaluation reports use synthetic holdout data only. They do not establish real-world accuracy.")
