"""Case endpoints: intake, specialist approval, physician sign-off. Stored in SQLite."""
import json, sqlite3
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from rag.analyzer import extract_only
from rag.workflow import triage

router = APIRouter()


def db():
    con = sqlite3.connect("cases.db")
    con.execute("CREATE TABLE IF NOT EXISTS cases (id INTEGER PRIMARY KEY, body TEXT)")
    return con


def save(case, case_id=None):
    with db() as con:
        cur = con.execute("INSERT OR REPLACE INTO cases VALUES (?, ?)", (case_id, json.dumps(case)))
        return case_id or cur.lastrowid


def load(case_id):
    row = db().execute("SELECT body FROM cases WHERE id=?", (case_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Case not found")
    return json.loads(row[0])


def assign(case, case_id=None):
    """Send the patient to one waiting specialist. Critical goes first,
    otherwise the shortest queue wins (ties: higher severity)."""
    pending = [p for p in case["panels"] if p["status"] == "pending"]
    if case.get("current") in [p["panel"] for p in pending]:
        return  # already in a queue: do not move the patient around
    if not pending:
        case["current"] = None
        return
    queues = {}
    for i, body in db().execute("SELECT id, body FROM cases"):
        other = json.loads(body)
        if i != case_id and not other["signed_off"] and other.get("current"):
            queues[other["current"]] = queues.get(other["current"], 0) + 1
    critical = [p for p in pending if p["severity"] == 3]
    chosen = critical[0] if critical else min(pending, key=lambda p: queues.get(p["panel"], 0))
    case["current"] = chosen["panel"]
    log(case, f"Sent to {chosen['panel']} ({queues.get(chosen['panel'], 0)} ahead)")


def log(case, text):
    from datetime import datetime
    case["audit"].append(f"{datetime.now():%Y-%m-%d %H:%M} {text}")


@router.get("/doctor")
def doctor_page():
    return FileResponse("static/doctor.html")


@router.post("/cases")
def create_case(text: str = Form(""), symptoms: str = Form(""), file: UploadFile = File(None)):
    if file and file.filename:
        kind = "pdf" if file.filename.lower().endswith(".pdf") else "image"
        data = extract_only(file_bytes=file.file.read(), file_type=kind)
    elif text.strip():
        data = extract_only(manual_text=text)
    else:
        raise HTTPException(400, "Add report text or a file")
    if "error" in data:
        raise HTTPException(422, data["error"])
    panels = triage(data, [s for s in symptoms.split(",") if s])
    case = {"patient": data.get("patient_name") or "Unnamed", "data": data,
            "panels": panels, "signed_off": False, "audit": []}
    log(case, "Case created and triaged")
    assign(case)
    return {"id": save(case)}


@router.get("/cases")
def list_cases():
    rows = db().execute("SELECT id, body FROM cases").fetchall()
    cases = []
    for i, b in rows:
        case = json.loads(b)
        if not case["signed_off"] and "current" not in case:  # cases saved earlier
            assign(case, i)
            save(case, i)
        cases.append({"id": i, **case})
    urgency = lambda c: max(p["severity"] for p in c["panels"])
    return sorted(cases, key=lambda c: (c["signed_off"], -urgency(c), c["id"]))


@router.post("/cases/{case_id}/panels/{panel}")
def update_panel(case_id: int, panel: str, action: str = Form(...), note: str = Form("")):
    case = load(case_id)
    p = next((p for p in case["panels"] if p["panel"] == panel), None)
    if case["signed_off"] or not p or action not in ("approve", "refer"):
        raise HTTPException(400, "Action not allowed")
    if action == "approve" and panel != case.get("current"):
        raise HTTPException(400, "This case is not in your queue yet")
    p["status"] = "approved" if action == "approve" else "pending"
    p["note"] = note
    log(case, f"{panel}: {action} {note}")
    assign(case, case_id)
    save(case, case_id)
    return case


@router.post("/cases/{case_id}/signoff")
def signoff(case_id: int):
    case = load(case_id)
    waiting = [p["panel"] for p in case["panels"] if p["status"] == "pending"]
    if waiting:
        raise HTTPException(400, "Still waiting for: " + ", ".join(waiting))
    case["signed_off"] = True
    log(case, "Physician signed off, including skipped panels")
    save(case, case_id)
    return case
