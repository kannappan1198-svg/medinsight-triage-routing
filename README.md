# 🏥 MedInsight Triage Routing

Turns a health check-up report into a specialist queue, so patients see only the specialists their results call for.

> ⚠️ Demo project. The thresholds have not been clinically reviewed. Not for real patient care.

## Flow

```
PDF / image / text report
        │  Groq LLM extracts the values
        ▼
LangGraph: score 6 panels in parallel (rule-based)
        │
        ▼
Route to ONE specialist at a time
        │  critical first, otherwise shortest queue
        ▼
Specialist approves or refers → physician signs off
```

## Panels

| Panel | Specialist | Inputs |
|---|---|---|
| Heart | Cardiologist | BP, LDL, HDL, total cholesterol, triglycerides |
| Lungs | Pulmonologist | SpO2, FEV1/FVC, chest X-ray |
| Liver | Hepatologist | ALT, AST, bilirubin |
| Kidney | Nephrologist | Creatinine, eGFR |
| Diabetes | Diabetologist | Fasting and post-meal glucose, HbA1c |
| General | General physician | Haemoglobin, BMI |

Severity: **0** normal · **1** borderline · **2** abnormal · **3** critical

## Design choices

- **Rules decide the routing**, so every decision can be explained. The LLM reads the report.
- **Patients stay in their queue** once assigned.
- **Panels not sent to a specialist** still go to the physician at sign-off.
- **Audit trail** records each routing step and action.

## Run

```bash
pip install -r requirements.txt
echo "GROQ_API_KEY=your_key" > .env    # Windows: create .env in Notepad
uvicorn main:app --reload
```

| Page | URL |
|---|---|
| Report analyzer | http://localhost:8000 |
| Doctor queue | http://localhost:8000/doctor |

## Tech stack

FastAPI · LangGraph · Groq · ChromaDB · SQLite

## Limitations

- No login or access control, so do not expose it publicly or enter real patient data.
- Queue length is the number of open cases, not consultation time.

## Author

**Kanna**, M.Tech AI & Data Science, SRMIST · [GitHub](https://github.com/kannappan1198-svg)
