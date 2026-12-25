"""Rule-based panel scoring. 0 normal, 1 borderline, 2 abnormal, 3 critical.
Demo thresholds: have a clinician review them."""

PANELS = {
    "heart":    ("Cardiologist",      ["systolic_bp", "diastolic_bp", "ldl", "hdl", "total_cholesterol", "triglycerides"]),
    "lungs":    ("Pulmonologist",     ["spo2", "fev1_fvc", "chest_xray_abnormal"]),
    "liver":    ("Hepatologist",      ["alt", "ast", "bilirubin"]),
    "kidney":   ("Nephrologist",      ["creatinine", "egfr"]),
    "diabetes": ("Diabetologist",     ["glucose_fasting", "glucose_postprandial", "hba1c"]),
    "general":  ("General physician", ["hemoglobin", "bmi"]),
}
SYMPTOMS = {"chest_pain": "heart", "breathlessness": "lungs", "cough": "lungs",
            "jaundice": "liver", "swelling": "kidney"}

# (borderline, abnormal, critical) cut-offs; None = no such level
HIGH = {"systolic_bp": (130, 140, 180), "diastolic_bp": (80, 90, 120), "ldl": (130, 160, None),
        "total_cholesterol": (200, 240, None), "triglycerides": (150, 200, 500),
        "alt": (41, 120, 500), "ast": (41, 120, 500), "bilirubin": (1.3, 3, 5),
        "glucose_fasting": (100, 126, 300), "glucose_postprandial": (140, 200, 350),
        "hba1c": (5.7, 6.5, 10), "bmi": (25, 30, None)}
LOW = {"spo2": (95, 92, 90), "egfr": (90, 60, 15), "glucose_fasting": (70, 70, 54),
       "bmi": (18.5, None, None)}


def value_of(data, name):
    entry = data.get(name)
    v = entry.get("value") if isinstance(entry, dict) else entry
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def score(name, v, gender):
    g = str(gender or "").strip().lower()[:1]
    female = g == "f"
    if name == "hemoglobin":
        low = 12.0 if female else 13.5      # unknown gender: stricter male range
        return 3 if v < 7 else 2 if v < 11 else 1 if v < low or v > 17.5 else 0
    if name == "creatinine":
        high = 1.04 if female else 1.35
        return 3 if v >= 4 else 2 if v > high else 0
    if name == "hdl":
        return 1 if v < (40 if g == "m" else 50) else 0
    if name == "fev1_fvc":
        v = v / 100 if v > 1 else v
        return 2 if v < 0.70 else 0
    level = 0
    for i, cut in enumerate(HIGH.get(name, ()), 1):
        if cut is not None and v >= cut:
            level = max(level, i)
    for i, cut in enumerate(LOW.get(name, ()), 1):
        if cut is not None and v < cut:
            level = max(level, i)
    return level


def assess_panel(panel, data, symptoms):
    specialist, fields = PANELS[panel]
    level, findings, tested = 0, [], False
    for f in fields:
        if f == "chest_xray_abnormal":
            x = data.get(f)
            if x is None:
                continue
            tested, s, v = True, 2 if x is True else 0, "abnormal"
        else:
            v = value_of(data, f)
            if v is None:
                continue
            tested, s = True, score(f, v, data.get("patient_gender"))
        if s:
            findings.append(f"{f}: {v}")
            level = max(level, s)
    for name in symptoms:
        if SYMPTOMS.get(name) == panel:
            findings.append(f"symptom: {name}")
            level = max(level, 2)
    route = level > 0
    return {"panel": panel, "specialist": specialist, "severity": level, "findings": findings,
            "status": "pending" if route else ("skip_suggested" if tested else "not_tested"),
            "note": ""}
