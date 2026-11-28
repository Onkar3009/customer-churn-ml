"""Explore model performance and estimate churn for one customer."""
import json
import altair as alt
import joblib
import pandas as pd
import streamlit as st
from src.ml_pipeline import MODELS, NUM, customers

st.set_page_config(page_title="Customer Churn Predictor",layout="wide")
st.title("Customer Churn Predictor")
if not (MODELS/"metrics.json").exists():
    st.info("Run python train.py to prepare the models.")
    st.stop()
report = json.loads((MODELS/"metrics.json").read_text())
scores = report["models"]
st.caption(f"Data source · {report['source']} | Stratified 20% holdout")
name = st.radio("Classifier",list(scores),horizontal=True)
selected = scores[name]
true_stays, false_alarms = selected["matrix"][0]
missed, caught = selected["matrix"][1]
st.caption(
    f"Key insight · {name} scored {selected['Accuracy']:.2%} accuracy and "
    f"{selected['Recall']:.2%} churn recall. The holdout contains "
    f"{true_stays + false_alarms} stays and {missed + caught} churns. "
    f"Correct stay predictions lift accuracy even though the model caught "
    f"only {caught} of the {missed + caught} churns."
)
st.dataframe(pd.DataFrame(scores).T.drop(columns="matrix").astype(float).rename(columns={"F1":"F1-Score"}))
@st.cache_resource
def load_model(name, modified):
    return joblib.load(MODELS/(name+".pkl"))
model = load_model(name,(MODELS/(name+".pkl")).stat().st_mtime_ns)
left,right = st.columns(2)
# Label both axes so false alarms and missed churns can be distinguished.
labels = ["Stay","Churn"]
cells = pd.DataFrame([(labels[i],labels[j],v) for i,row in enumerate(scores[name]["matrix"]) for j,v in enumerate(row)],
                     columns=["Actual","Predicted","Count"])
base = alt.Chart(cells).encode(x="Predicted:N",y="Actual:N")
left.subheader("Confusion matrix")
left.altair_chart(base.mark_rect().encode(color=alt.Color("Count:Q",scale=alt.Scale(scheme="purples"))) +
                  base.mark_text().encode(text="Count:Q",color=alt.condition(alt.datum.Count>cells.Count.max()/2,alt.value("white"),alt.value("black"))))
clf = model.steps[-1][1]
weights = clf.coef_[0] if hasattr(clf,"coef_") else clf.feature_importances_
s = pd.Series(weights,index=model.steps[0][1].get_feature_names_out())
right.subheader("Coefficients" if hasattr(clf,"coef_") else "Feature importance")
right.bar_chart(s.loc[s.abs().nlargest(10).index],horizontal=True)
st.subheader("Live prediction")
df = customers().drop(columns=["customerID","Churn"])
with st.form("customer"):
    cols = st.columns(3)
    row = {}
    for i,key in enumerate(df):
        col = cols[i%3]
        row[key] = (col.number_input(key,min_value=0.0,value=float(df[key].median()),
                                     step=1.0 if key=="tenure" else 0.01) if key in NUM else
                    col.selectbox(key,sorted(df[key].unique())))
    submit = st.form_submit_button("Predict churn")
if submit:
    p = model.predict_proba(pd.DataFrame([row]))[0,1]
    st.metric("Prediction","Churn" if p>=.5 else "Stay")
    st.write(f"Churn probability: {p:.1%}")
