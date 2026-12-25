"""python evaluate.py        -> rules + LangGraph
   python evaluate.py --llm  -> also a plain-LLM baseline
Label `expected` yourself or with a doctor, not from the rules."""
import csv, json, sys
from dotenv import load_dotenv
load_dotenv()
from rag.panels import PANELS
from rag.workflow import triage


def plain_llm(row):
    from rag.analyzer import client, TEXT_MODEL, parse_json
    data = {k: v for k, v in row.items() if k not in ("id", "expected") and v}
    r = client.chat.completions.create(
        model=TEXT_MODEL, temperature=0,
        messages=[{"role": "user", "content": f"Patient: {json.dumps(data)}\nWhich of {list(PANELS)} need a specialist review? Reply only as JSON: {{\"panels\": []}}"}])
    return set(parse_json(r.choices[0].message.content)["panels"])


def rules(row):
    symptoms = [s for s in row["symptoms"].split(";") if s]
    return {p["panel"] for p in triage(row, symptoms) if p["status"] == "pending"}


def report(name, predict, rows):
    tp = fp = fn = 0
    for row in rows:
        truth, pred = {x for x in row["expected"].split(";") if x}, predict(row)
        tp += len(truth & pred); fp += len(pred - truth); fn += len(truth - pred)
        if truth != pred:
            print(f"  case {row['id']}: expected {truth or '-'}, got {pred or '-'}")
    p, r = tp / (tp + fp or 1), tp / (tp + fn or 1)
    print(f"{name}: precision {p:.2f}  recall {r:.2f}  F1 {2*p*r/(p+r or 1):.2f}  (n={len(rows)})")


rows = list(csv.DictReader(open("test_cases.csv")))
report("Pipeline", rules, rows)
if "--llm" in sys.argv:
    report("Plain LLM", plain_llm, rows)
