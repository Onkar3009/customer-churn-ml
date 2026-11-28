"""Clean customer records and compare two classifiers on the same unseen customers."""
import json
import time
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.data_source import ROOT, prepare

MODELS = ROOT / "models"
NUM = ["tenure","MonthlyCharges","TotalCharges"]
def customers():
    df = pd.read_csv(prepare())
    df["TotalCharges"] = pd.to_numeric(df.TotalCharges, errors="coerce")
    return df

def train():
    started = time.perf_counter()
    df = customers()
    x = df.drop(columns=["customerID","Churn"])
    y = df.Churn.map({"Yes":1,"No":0})
    a,b,c,d = train_test_split(x,y,test_size=.2,stratify=y,random_state=42)
    results = {}
    MODELS.mkdir(exist_ok=True)
    for name,clf in [("Logistic Regression",LogisticRegression(max_iter=400)),
                     ("Random Forest",RandomForestClassifier(n_estimators=80,min_samples_leaf=3,n_jobs=2,random_state=42))]:
        # Fit imputers and encoders on training rows only to protect the test split.
        prep = ColumnTransformer([("num",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),NUM),
                                  ("cat",OneHotEncoder(handle_unknown="ignore"),x.columns.difference(NUM).tolist())])
        model = make_pipeline(prep,clf).fit(a,c)
        pred = model.predict(b)
        p,r,f,_ = precision_recall_fscore_support(d,pred,average="binary",zero_division=0)
        results[name] = dict(Accuracy=accuracy_score(d,pred),Precision=p,Recall=r,F1=f,
                             matrix=confusion_matrix(d,pred,labels=[0,1]).tolist())
        joblib.dump(model, MODELS / (name+".pkl"))
    report = dict(models=results,source="Synthetic" if str(df.customerID.iloc[0]).startswith("SYN-") else "IBM Telco",
                  training_seconds=time.perf_counter()-started)
    (MODELS/"metrics.json").write_text(json.dumps(report,indent=2))
