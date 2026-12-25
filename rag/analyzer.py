"""
rag/analyzer.py
Core pipeline:
  1. Extract text/values from PDF, image, or manual input
  2. Parse biomarkers via Groq Vision LLM
  3. RAG-retrieve relevant guidelines from ChromaDB
  4. Generate structured summary + exercise plan via Groq LLM
"""

import os
import base64
import json
import re
import pdfplumber
import fitz  # PyMuPDF
from PIL import Image
from io import BytesIO
from groq import Groq
from rag.knowledge_base import build_vectorstore, retrieve_guidelines

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
vectorstore = None  # lazy-loaded
TEXT_MODEL = os.getenv("GROQ_TEXT_MODEL", "openai/gpt-oss-120b")
VISION_MODEL = os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")


def parse_json(raw: str) -> dict:
    """Pull the JSON object out of a model reply."""
    raw = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S)
    return json.loads(raw[raw.find("{"):raw.rfind("}") + 1])


def get_vectorstore():
    global vectorstore
    if vectorstore is None:
        vectorstore = build_vectorstore()
    return vectorstore


# ── 1. INPUT EXTRACTION ───────────────────────────────────────────────────────

def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract all text from a PDF file."""
    text_parts = []
    with pdfplumber.open(BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                text_parts.append(t)
    return "\n".join(text_parts)


def pdf_page_to_image_base64(file_bytes: bytes, page_num: int = 0) -> str:
    """Convert first page of PDF to base64 image for vision model."""
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    page = doc[page_num]
    mat = fitz.Matrix(2.0, 2.0)  # 2x zoom for better OCR
    pix = page.get_pixmap(matrix=mat)
    img_bytes = pix.tobytes("png")
    return base64.b64encode(img_bytes).decode("utf-8")


def image_to_base64(file_bytes: bytes) -> str:
    """Convert image bytes to base64."""
    img = Image.open(BytesIO(file_bytes))
    if img.mode != "RGB":
        img = img.convert("RGB")
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ── 2. VISION EXTRACTION ─────────────────────────────────────────────────────

EXTRACTION_PROMPT = """You are a medical report OCR expert. 
Carefully read this medical report image and extract ALL lab values and biomarkers.

Return ONLY a valid JSON object with this exact structure (use null for missing values):
{
  "patient_name": "string or null",
  "patient_age": "string or null", 
  "patient_gender": "string or null",
  "report_date": "string or null",
  "glucose_fasting": {"value": number_or_null, "unit": "mg/dL"},
  "glucose_postprandial": {"value": number_or_null, "unit": "mg/dL"},
  "hba1c": {"value": number_or_null, "unit": "%"},
  "systolic_bp": {"value": number_or_null, "unit": "mmHg"},
  "diastolic_bp": {"value": number_or_null, "unit": "mmHg"},
  "total_cholesterol": {"value": number_or_null, "unit": "mg/dL"},
  "ldl": {"value": number_or_null, "unit": "mg/dL"},
  "hdl": {"value": number_or_null, "unit": "mg/dL"},
  "triglycerides": {"value": number_or_null, "unit": "mg/dL"},
  "hemoglobin": {"value": number_or_null, "unit": "g/dL"},
  "creatinine": {"value": number_or_null, "unit": "mg/dL"},
  "bmi": {"value": number_or_null, "unit": "kg/m²"},
  "spo2": {"value": number_or_null, "unit": "%"},
  "fev1_fvc": {"value": number_or_null, "unit": "ratio"},
  "egfr": {"value": number_or_null, "unit": "mL/min/1.73m2"},
  "alt": {"value": number_or_null, "unit": "U/L"},
  "ast": {"value": number_or_null, "unit": "U/L"},
  "bilirubin": {"value": number_or_null, "unit": "mg/dL"},
  "chest_xray_abnormal": true_false_or_null,
  "other_findings": ["string"]
}
Return ONLY the JSON. No explanation, no markdown, no preamble."""


def extract_biomarkers_from_image(image_b64: str) -> dict:
    """Use Groq Vision (the Groq vision model) to extract biomarkers from image."""
    response = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                {"type": "text", "text": EXTRACTION_PROMPT}
            ]
        }],
        max_tokens=4000,
        temperature=0.1
    )
    raw = response.choices[0].message.content.strip()
    # Strip markdown fences if present
    raw = re.sub(r"```json|```", "", raw).strip()
    try:
        return parse_json(raw)
    except json.JSONDecodeError:
        return {"error": "Could not parse biomarkers from image", "raw": raw}


def extract_biomarkers_from_text(text: str) -> dict:
    """Use Groq LLM to extract biomarkers from raw text."""
    response = client.chat.completions.create(
        model=TEXT_MODEL,
        messages=[
            {"role": "system", "content": "You are a medical data extractor. Extract lab values and return only valid JSON."},
            {"role": "user", "content": f"Extract all biomarkers from this medical report text:\n\n{text}\n\n{EXTRACTION_PROMPT}"}
        ],
        max_tokens=4000,
        temperature=0.1
    )
    raw = response.choices[0].message.content.strip()
    raw = re.sub(r"```json|```", "", raw).strip()
    try:
        return parse_json(raw)
    except json.JSONDecodeError:
        return {"error": "Could not parse text", "raw": raw}


# ── 3. SEVERITY CLASSIFICATION ────────────────────────────────────────────────

def classify_biomarker(name: str, value: float, gender: str = "unknown") -> dict:
    """Return status, emoji, color class, and range info for a biomarker."""
    rules = {
        "glucose_fasting": [
            (0, 70,    "Low",    "🔵", "low"),
            (70, 99,   "Normal", "🟢", "normal"),
            (100, 125, "Pre-diabetic", "🟡", "warning"),
            (126, 9999,"High",   "🔴", "danger"),
        ],
        "total_cholesterol": [
            (0, 199,   "Normal",          "🟢", "normal"),
            (200, 239, "Borderline High", "🟡", "warning"),
            (240, 9999,"High",            "🔴", "danger"),
        ],
        "ldl": [
            (0, 99,    "Optimal",         "🟢", "normal"),
            (100, 129, "Near Optimal",    "🟢", "normal"),
            (130, 159, "Borderline High", "🟡", "warning"),
            (160, 9999,"High",            "🔴", "danger"),
        ],
        "hdl": [
            (0, 39,    "Low (Risk)",  "🔴", "danger"),
            (40, 59,   "Normal",      "🟡", "warning"),
            (60, 9999, "Protective",  "🟢", "normal"),
        ],
        "triglycerides": [
            (0, 149,   "Normal",          "🟢", "normal"),
            (150, 199, "Borderline High", "🟡", "warning"),
            (200, 9999,"High",            "🔴", "danger"),
        ],
        "hemoglobin": [
            (0, 11.9,  "Low (Anemia)",  "🔴", "danger"),
            (12, 17.5, "Normal",        "🟢", "normal"),
            (17.6,9999,"High",          "🟡", "warning"),
        ],
        "creatinine": [
            (0, 0.59,  "Low",    "🟡", "warning"),
            (0.6, 1.35,"Normal", "🟢", "normal"),
            (1.36,9999,"High",   "🔴", "danger"),
        ],
        "bmi": [
            (0, 18.4,  "Underweight", "🟡", "warning"),
            (18.5,24.9,"Normal",      "🟢", "normal"),
            (25, 29.9, "Overweight",  "🟡", "warning"),
            (30, 9999, "Obese",       "🔴", "danger"),
        ],
        "hba1c": [
            (0, 5.6,   "Normal",      "🟢", "normal"),
            (5.7, 6.4, "Pre-diabetic","🟡", "warning"),
            (6.5, 9999,"Diabetic",    "🔴", "danger"),
        ],
    }
    ranges = rules.get(name, [])
    for (lo, hi, label, emoji, css) in ranges:
        if lo <= value <= hi:
            return {"status": label, "emoji": emoji, "css": css}
    return {"status": "Unknown", "emoji": "⚪", "css": "unknown"}


# ── 4. SUMMARY + RECOMMENDATIONS ─────────────────────────────────────────────

SUMMARY_SYSTEM = """You are a compassionate health advisor AI.
Given extracted biomarkers and relevant medical guidelines, produce:

1. A plain-English health summary (what each value means for this person)
2. A personalized exercise and lifestyle plan with SPECIFIC durations and frequencies

Rules:
- Be warm, clear, and non-alarming in tone
- Always recommend consulting a doctor for diagnosis
- Give specific exercise names, durations (e.g. "30 minutes"), and frequency (e.g. "5x/week")
- Structure the exercise plan by biomarker issue
- Reference the guidelines provided

Format your response as JSON:
{
  "overall_health_status": "string (1-2 sentences)",
  "key_concerns": ["list of concerning biomarkers"],
  "biomarker_insights": {
    "biomarker_name": "plain English explanation"
  },
  "exercise_plan": [
    {
      "activity": "Activity name",
      "duration": "X minutes",
      "frequency": "X days/week",
      "benefit": "What it addresses",
      "intensity": "Light/Moderate/Vigorous"
    }
  ],
  "diet_tips": ["tip1", "tip2", "tip3"],
  "lifestyle_tips": ["tip1", "tip2"],
  "doctor_alert": "string — when to see a doctor urgently (or null)"
}
Return ONLY valid JSON."""


def generate_summary_and_plan(biomarkers: dict, rag_context: str) -> dict:
    """Generate health summary and exercise plan using Groq + RAG context."""
    # Build a clean biomarker string for the prompt
    bm_str = json.dumps(biomarkers, indent=2)

    response = client.chat.completions.create(
        model=TEXT_MODEL,
        messages=[
            {"role": "system", "content": SUMMARY_SYSTEM},
            {"role": "user", "content": f"""
PATIENT BIOMARKERS:
{bm_str}

RELEVANT MEDICAL GUIDELINES (use these for recommendations):
{rag_context}

Generate the health summary and personalized exercise plan.
"""}
        ],
        max_tokens=6000,
        temperature=0.3
    )
    raw = response.choices[0].message.content.strip()
    raw = re.sub(r"```json|```", "", raw).strip()
    try:
        return parse_json(raw)
    except json.JSONDecodeError:
        return {"error": "Could not generate summary", "raw": raw}


# ── 5. MAIN PIPELINE ──────────────────────────────────────────────────────────

def extract_only(file_bytes=None, file_type=None, manual_text=None) -> dict:
    """Extraction step alone, used by the triage workflow."""
    if manual_text:
        return extract_biomarkers_from_text(manual_text)
    if file_type == "pdf":
        text = extract_text_from_pdf(file_bytes)
        if text.strip():
            return extract_biomarkers_from_text(text)
        return extract_biomarkers_from_image(pdf_page_to_image_base64(file_bytes))
    return extract_biomarkers_from_image(image_to_base64(file_bytes))


def analyze_report(
    file_bytes: bytes = None,
    file_type: str = None,   # "pdf", "image"
    manual_text: str = None
) -> dict:
    """
    Full pipeline: extract → classify → RAG → summarize.
    Returns complete analysis dict.
    """
    # Step 1: Extract biomarkers
    biomarkers = {}
    extraction_method = ""

    if file_bytes and file_type == "pdf":
        text = extract_text_from_pdf(file_bytes)
        if text.strip():
            biomarkers = extract_biomarkers_from_text(text)
            extraction_method = "PDF text extraction"
        else:
            # Scanned PDF — use vision on first page
            img_b64 = pdf_page_to_image_base64(file_bytes)
            biomarkers = extract_biomarkers_from_image(img_b64)
            extraction_method = "Vision OCR (scanned PDF)"

    elif file_bytes and file_type == "image":
        img_b64 = image_to_base64(file_bytes)
        biomarkers = extract_biomarkers_from_image(img_b64)
        extraction_method = "Vision OCR (image)"

    elif manual_text:
        biomarkers = extract_biomarkers_from_text(manual_text)
        extraction_method = "Manual text input"

    if "error" in biomarkers:
        return {"success": False, "error": biomarkers.get("error", "Extraction failed")}

    # Step 2: Classify each biomarker
    classifications = {}
    gender = biomarkers.get("patient_gender", "unknown") or "unknown"
    numeric_fields = [
        "glucose_fasting", "glucose_postprandial", "hba1c",
        "total_cholesterol", "ldl", "hdl", "triglycerides",
        "hemoglobin", "creatinine", "bmi"
    ]
    for field in numeric_fields:
        entry = biomarkers.get(field, {})
        if isinstance(entry, dict):
            val = entry.get("value")
            if val is not None:
                classifications[field] = {
                    "value": val,
                    "unit": entry.get("unit", ""),
                    **classify_biomarker(field, val, gender)
                }

    # BP classification
    sys_bp = biomarkers.get("systolic_bp", {})
    dia_bp = biomarkers.get("diastolic_bp", {})
    if isinstance(sys_bp, dict) and sys_bp.get("value"):
        s = sys_bp["value"]
        d = dia_bp.get("value", 80) if isinstance(dia_bp, dict) else 80
        if s < 120:
            bp_status = ("Normal", "🟢", "normal")
        elif s < 130:
            bp_status = ("Elevated", "🟡", "warning")
        elif s < 140:
            bp_status = ("Stage 1 Hypertension", "🟠", "warning")
        elif s < 180:
            bp_status = ("Stage 2 Hypertension", "🔴", "danger")
        else:
            bp_status = ("Hypertensive Crisis", "🚨", "danger")
        classifications["blood_pressure"] = {
            "value": f"{s}/{d}",
            "unit": "mmHg",
            "status": bp_status[0],
            "emoji": bp_status[1],
            "css": bp_status[2]
        }

    # Step 3: Build RAG query from problem areas
    concerns = [k for k, v in classifications.items() if v.get("css") in ("danger", "warning")]
    rag_query = "exercise and diet recommendations for " + ", ".join(concerns) if concerns else "general health wellness exercise"
    vs = get_vectorstore()
    rag_context = retrieve_guidelines(vs, rag_query, k=6)

    # Step 4: Generate summary + plan
    summary = generate_summary_and_plan(biomarkers, rag_context)

    return {
        "success": True,
        "extraction_method": extraction_method,
        "patient_info": {
            "name": biomarkers.get("patient_name"),
            "age": biomarkers.get("patient_age"),
            "gender": biomarkers.get("patient_gender"),
            "date": biomarkers.get("report_date"),
        },
        "classifications": classifications,
        "summary": summary,
        "rag_sources": list(set([
            chunk.split("]")[0].replace("[", "")
            for chunk in rag_context.split("\n\n") if chunk.startswith("[")
        ]))
    }
