"""Web app for price prediction.  Run: python app.py  then open http://127.0.0.1:5000"""
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request

MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"
if not MODEL_PATH.exists():
    raise SystemExit("model.joblib not found. Run 'python train.py' first.")

bundle = joblib.load(MODEL_PATH)  # only load a model file you trained yourself
app = Flask(__name__)

LABELS = {
    "car_age": "Manufacturing year", "km_driven": "Kilometres driven",
    "mileage": "Mileage (kmpl or km/kg)", "engine": "Engine (CC)",
    "max_power": "Max power (bhp)", "seats": "Seats",
    "present_price": "New showroom price (Rs)", "brand": "Brand", "fuel": "Fuel type",
    "seller_type": "Seller type", "transmission": "Transmission", "owner": "Owner",
}


def form_fields():
    """Build the input fields from what the model was trained on."""
    fields = []
    for col in bundle["categorical"]:
        fields.append({"name": col, "label": LABELS[col], "options": bundle["choices"][col]})
    for col in bundle["numeric"]:
        low, high, mid = bundle["ranges"][col]
        label, year = LABELS[col], bundle["reference_year"]
        if col == "car_age" and year:
            low, high, mid = year - high, year - low, year - mid
        elif col == "car_age":
            label = "Car age (years)"
        step = "any" if col in ("mileage", "max_power", "present_price") else "1"
        if step == "1":
            mid = int(round(mid))
        fields.append({"name": col, "label": label, "min": low, "max": high,
                       "default": mid, "step": step, "options": None})
    return fields


def read_input(form):
    """Validate the form and convert it into a one-row DataFrame."""
    row = {}
    for field in form_fields():
        name, value = field["name"], form.get(field["name"], "").strip()
        if field["options"] is not None:
            if value not in field["options"]:
                raise ValueError(f"Choose a valid {field['label']}.")
            row[name] = value
            continue
        try:
            number = float(value)
        except ValueError:
            raise ValueError(f"{field['label']} must be a number.") from None
        if not field["min"] <= number <= field["max"]:
            raise ValueError(f"{field['label']} must be between "
                             f"{field['min']:g} and {field['max']:g}.")
        if name == "car_age" and bundle["reference_year"]:
            number = bundle["reference_year"] - number
        row[name] = number
    return pd.DataFrame([row])[bundle["numeric"] + bundle["categorical"]]


@app.route("/", methods=["GET", "POST"])
def home():
    price, error = None, None
    if request.method == "POST":
        try:
            price = float(bundle["model"].predict(read_input(request.form))[0])
        except ValueError as exc:
            error = str(exc)
    return render_template("index.html", fields=form_fields(), price=price, error=error,
                           metrics=bundle["metrics"], values=request.form)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
