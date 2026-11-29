"""Heart disease risk demo: FastAPI app for Vercel (educational use only)."""
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

app = FastAPI(title="Heart Disease Risk Demo")

# The model file sits next to this script, inside the api/ folder
MODEL_PATH = Path(__file__).parent / "heart_model_vercel.joblib"
model = joblib.load(MODEL_PATH)

# Feature order MUST match training:
# age, sex, blood_pressure, cholesterol, bmi, smoker, diabetes,
# physical_activity, family_history, stress_level


class Patient(BaseModel):
    age: int = Field(ge=30, le=79)
    sex: Literal["Male", "Female"]
    blood_pressure: int = Field(ge=90, le=179)
    cholesterol: int = Field(ge=150, le=299)
    bmi: float = Field(ge=18.1, le=40.0)
    smoker: Literal["Yes", "No"]
    diabetes: Literal["Yes", "No"]
    physical_activity: int = Field(ge=0, le=4)
    family_history: Literal["Yes", "No"]
    stress_level: int = Field(ge=1, le=9)


def to_features(p: Patient) -> np.ndarray:
    yes = lambda v: 1.0 if v == "Yes" else 0.0
    return np.array([[
        p.age,
        1.0 if p.sex == "Male" else 0.0,
        p.blood_pressure,
        p.cholesterol,
        p.bmi,
        yes(p.smoker),
        yes(p.diabetes),
        p.physical_activity,
        yes(p.family_history),
        p.stress_level,
    ]], dtype=float)


@app.get("/health")
def health():
    return {"status": "ok"}


def run_prediction(p: Patient):
    prob = float(model.predict_proba(to_features(p))[0][1])
    label = int(prob >= 0.5)
    return {
        "prediction": label,
        "result": "Heart disease likely" if label == 1 else "Heart disease unlikely",
        "probability": round(prob, 3),
    }


# Vercel may pass the original path (/predict) or the rewrite target (/api/index),
# so the prediction is available on both. The catch-all routes at the bottom make
# sure the page and the prediction are found whatever path arrives.
@app.post("/predict")
def predict(p: Patient):
    return run_prediction(p)


@app.post("/api/index")
def predict_alt(p: Patient):
    return run_prediction(p)


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Heart Disease Risk Demo</title>
<style>
  :root { --bg:#f5f6f8; --card:#ffffff; --text:#1c1e21; --muted:#5f6670; --line:#d5d9df; --accent:#8c1c2b; --warn:#fff4d6; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#16181b; --card:#1f2226; --text:#eceef1; --muted:#a2a9b3; --line:#3a3f46; --accent:#d5566a; --warn:#3a3217; }
  }
  * { box-sizing: border-box; }
  body { margin:0; padding:24px 16px; background:var(--bg); color:var(--text); font-family:system-ui,-apple-system,Segoe UI,Roboto,Arial,sans-serif; }
  main { max-width:640px; margin:0 auto; background:var(--card); border:1px solid var(--line); border-radius:12px; padding:24px; }
  h1 { margin:0 0 4px; font-size:1.5rem; }
  p.sub { margin:0 0 16px; color:var(--muted); }
  .note { background:var(--warn); border-radius:8px; padding:10px 12px; font-size:.9rem; margin-bottom:18px; }
  form { display:grid; grid-template-columns:1fr 1fr; gap:14px 16px; }
  label { display:flex; flex-direction:column; font-size:.9rem; gap:4px; }
  label span.r { color:var(--muted); font-size:.8rem; }
  input, select { padding:9px 10px; border:1px solid var(--line); border-radius:8px; font-size:1rem; background:var(--card); color:var(--text); }
  button { grid-column:1 / -1; padding:12px; border:0; border-radius:8px; background:var(--accent); color:#fff; font-size:1rem; cursor:pointer; }
  button:disabled { opacity:.6; cursor:wait; }
  #out { margin-top:20px; padding:14px; border:1px solid var(--line); border-radius:8px; display:none; }
  #out.show { display:block; }
  #out b { font-size:1.15rem; }
  .err { color:#c0392b; }
  @media (max-width:520px) { form { grid-template-columns:1fr; } }
</style>
</head>
<body>
<main>
  <h1>Heart Disease Risk Demo</h1>
  <p class="sub">Enter the patient details and click Predict.</p>
  <div class="note"><b>Educational demo only. Not medical advice.</b> The model was trained on a small synthetic dataset and performed only slightly better than guessing, so its output must not be used for any health decision.</div>
  <form id="f">
    <label>Age <span class="r">30 to 79</span><input type="number" name="age" min="30" max="79" value="55" required></label>
    <label>Sex <span class="r">&nbsp;</span><select name="sex"><option>Male</option><option>Female</option></select></label>
    <label>Blood pressure <span class="r">90 to 179</span><input type="number" name="blood_pressure" min="90" max="179" value="130" required></label>
    <label>Cholesterol <span class="r">150 to 299</span><input type="number" name="cholesterol" min="150" max="299" value="220" required></label>
    <label>BMI <span class="r">18.1 to 40.0</span><input type="number" step="0.1" name="bmi" min="18.1" max="40" value="29" required></label>
    <label>Smoker <span class="r">&nbsp;</span><select name="smoker"><option>No</option><option>Yes</option></select></label>
    <label>Diabetes <span class="r">&nbsp;</span><select name="diabetes"><option>No</option><option>Yes</option></select></label>
    <label>Physical activity <span class="r">0 to 4</span><input type="number" name="physical_activity" min="0" max="4" value="2" required></label>
    <label>Family history <span class="r">&nbsp;</span><select name="family_history"><option>No</option><option>Yes</option></select></label>
    <label>Stress level <span class="r">1 to 9</span><input type="number" name="stress_level" min="1" max="9" value="5" required></label>
    <button type="submit" id="btn">Predict</button>
  </form>
  <div id="out" aria-live="polite"></div>
</main>
<script>
  const f = document.getElementById("f"), out = document.getElementById("out"), btn = document.getElementById("btn");
  const ints = ["age", "blood_pressure", "cholesterol", "physical_activity", "stress_level"];
  f.addEventListener("submit", async (e) => {
    e.preventDefault();
    const d = Object.fromEntries(new FormData(f).entries());
    ints.forEach(k => d[k] = parseInt(d[k], 10));
    d.bmi = parseFloat(d.bmi);
    btn.disabled = true; out.className = "show"; out.textContent = "Working...";
    try {
      const r = await fetch("/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(d) });
      if (!r.ok) throw new Error("Check that every value is inside its range.");
      const j = await r.json();
      out.innerHTML = "<b>" + j.result + "</b><br>Estimated probability of heart disease: " + Math.round(j.probability * 100) + "%<br><small>The model\\u2019s own estimate, not a diagnosis.</small>";
    } catch (err) {
      out.innerHTML = '<span class="err">' + err.message + "</span>";
    } finally { btn.disabled = false; }
  });
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE


@app.post("/{full_path:path}")
def predict_any(full_path: str, p: Patient):
    return run_prediction(p)


@app.get("/{full_path:path}", response_class=HTMLResponse)
def page_any(full_path: str):
    return PAGE