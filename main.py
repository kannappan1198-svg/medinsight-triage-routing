"""
main.py — FastAPI backend for Medical Report Analyzer
Endpoints:
  POST /analyze/upload  — PDF or image file
  POST /analyze/manual  — manual text / typed values
  GET  /health          — health check
  GET  /               — serves index.html
"""

import os
import json
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv

load_dotenv()

from rag.analyzer import analyze_report
from cases import router

app = FastAPI(
    title="MedScan AI",
    description="Multimodal Medical Report Analyzer with RAG-powered health recommendations",
    version="1.0.0"
)

app.include_router(router)

# Serve static files
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.get("/health")
async def health_check():
    return {"status": "ok", "model": "qwen3.8-27b + gpt-oss-120b"}


@app.post("/analyze/upload")
async def analyze_uploaded_file(file: UploadFile = File(...)):
    """Analyze a PDF or image medical report."""
    if not os.getenv("GROQ_API_KEY"):
        raise HTTPException(status_code=500, detail="GROQ_API_KEY not configured")

    filename = file.filename.lower()
    file_bytes = await file.read()

    if filename.endswith(".pdf"):
        file_type = "pdf"
    elif any(filename.endswith(ext) for ext in [".jpg", ".jpeg", ".png", ".webp", ".bmp"]):
        file_type = "image"
    else:
        raise HTTPException(status_code=400, detail="Unsupported file type. Upload PDF or image (JPG/PNG).")

    if len(file_bytes) > 10 * 1024 * 1024:  # 10MB limit
        raise HTTPException(status_code=400, detail="File too large. Maximum 10MB.")

    result = analyze_report(file_bytes=file_bytes, file_type=file_type)

    if not result.get("success"):
        raise HTTPException(status_code=422, detail=result.get("error", "Analysis failed"))

    return JSONResponse(content=result)


@app.post("/analyze/manual")
async def analyze_manual_input(text: str = Form(...)):
    """Analyze manually entered biomarker values or report text."""
    if not text.strip():
        raise HTTPException(status_code=400, detail="Input text cannot be empty")

    if not os.getenv("GROQ_API_KEY"):
        raise HTTPException(status_code=500, detail="GROQ_API_KEY not configured")

    result = analyze_report(manual_text=text)

    if not result.get("success"):
        raise HTTPException(status_code=422, detail=result.get("error", "Analysis failed"))

    return JSONResponse(content=result)
