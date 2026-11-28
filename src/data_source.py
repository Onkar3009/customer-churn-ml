"""Fetch the IBM customer table or create a repeatable offline practice dataset."""
import csv
import io
import math
import random
from pathlib import Path
from urllib.request import urlopen
from urllib.error import URLError

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "data/telco_churn.csv"
URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

def synthetic():
    # Draw related service choices, prices and labels to mimic a subscription business.
    rng = random.Random(42)
    for i in range(2000):
        tenure = rng.randrange(73)
        contract = rng.choices(["Month-to-month", "One year", "Two year"], [55, 24, 21])[0]
        internet = rng.choice(["DSL", "Fiber optic", "No"])
        phone = rng.choice(["Yes", "Yes", "Yes", "No"])
        row = dict(customerID=f"SYN-{i:05}", gender=rng.choice(["Female","Male"]),
                   SeniorCitizen=int(rng.random()<0.16), Partner=rng.choice(["Yes","No"]),
                   Dependents=rng.choice(["Yes","No","No"]), tenure=tenure, PhoneService=phone,
                   MultipleLines=rng.choice(["Yes","No"]) if phone=="Yes" else "No phone service",
                   InternetService=internet)
        extras = ["OnlineSecurity","OnlineBackup","DeviceProtection","TechSupport","StreamingTV","StreamingMovies"]
        for name in extras:
            row[name] = "No internet service" if internet=="No" else rng.choice(["Yes","No"])
        price = round(12 + 10*(phone=="Yes") + {"No":0,"DSL":25,"Fiber optic":45}[internet]
                      + 5*sum(row[k]=="Yes" for k in extras) + rng.uniform(-2,2),2)
        logit = -1.25 + 1.65*(contract=="Month-to-month") - 0.035*tenure + 0.65*(internet=="Fiber optic")
        row.update(Contract=contract, PaperlessBilling=rng.choice(["Yes","No"]),
                   PaymentMethod=rng.choice(["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"]),
                   MonthlyCharges=price, TotalCharges=round(price*tenure,2) if tenure else " ",
                   Churn="Yes" if rng.random()<1/(1+math.exp(-logit)) else "No")
        yield row

def prepare():
    if FILE.exists():
        return FILE
    FILE.parent.mkdir(exist_ok=True)
    try:
        with urlopen(URL, timeout=8) as response:
            data = response.read().decode("utf-8-sig")
        header = next(csv.reader(io.StringIO(data)))
        if not set(next(synthetic())).issubset(header):
            raise ValueError("Unexpected Telco columns")
    except (URLError, OSError, ValueError, StopIteration):
        rows = list(synthetic())
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
        data = buffer.getvalue()
    FILE.write_bytes(data.encode("utf-8"))
    return FILE

if __name__ == "__main__":
    print(prepare())
