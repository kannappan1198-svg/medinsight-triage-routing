"""
rag/knowledge_base.py
Builds and queries the ChromaDB vector store from embedded medical guidelines.
No external PDF download needed — guidelines are embedded directly as text chunks.
"""

import os
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_community.embeddings import HuggingFaceEmbeddings

CHROMA_DIR = os.path.join(os.path.dirname(__file__), "..", "chroma_db")

# ── Embedded medical knowledge ────────────────────────────────────────────────
MEDICAL_GUIDELINES = [
    # GLUCOSE
    {
        "content": """Fasting Blood Glucose Levels (ADA 2024 Guidelines):
Normal: 70–99 mg/dL. Pre-diabetes (Impaired Fasting Glucose): 100–125 mg/dL.
Diabetes: 126 mg/dL or above on two separate tests.
High glucose (hyperglycemia) increases risk of kidney disease, nerve damage, and cardiovascular disease.
Low glucose (hypoglycemia) below 70 mg/dL can cause dizziness, confusion, and fainting.""",
        "source": "ADA 2024", "category": "glucose"
    },
    {
        "content": """Exercise recommendations for high blood glucose (ADA 2024):
- Brisk walking 30 minutes after each meal reduces post-meal glucose spikes by 15–22%.
- Cycling at moderate intensity for 45 minutes, 5 days/week improves insulin sensitivity.
- Yoga (specifically Sun Salutation / Surya Namaskar) 20 minutes daily reduces fasting glucose by 10–15 mg/dL over 3 months.
- Avoid high-intensity exercise if fasting glucose > 250 mg/dL without consulting a doctor.
- Swimming 30 minutes, 3x/week is ideal for diabetics with joint issues.""",
        "source": "ADA Exercise Guidelines 2024", "category": "glucose_exercise"
    },
    {
        "content": """Diet recommendations for high blood glucose:
- Reduce refined carbohydrates (white rice, white bread, sugary drinks).
- Increase fiber intake: vegetables, legumes, whole grains slow glucose absorption.
- Eat smaller, more frequent meals to avoid glucose spikes.
- Choose low glycemic index (GI) foods: oats, barley, lentils, most fruits and vegetables.
- Limit alcohol consumption as it can cause unpredictable glucose swings.""",
        "source": "ADA Nutrition Guidelines 2024", "category": "glucose_diet"
    },

    # BLOOD PRESSURE
    {
        "content": """Blood Pressure Classification (AHA/ACC 2023):
Normal: Less than 120/80 mmHg.
Elevated: Systolic 120–129 and diastolic less than 80.
Stage 1 Hypertension: Systolic 130–139 or diastolic 80–89 mmHg.
Stage 2 Hypertension: Systolic 140+ or diastolic 90+ mmHg.
Hypertensive Crisis: Systolic over 180 and/or diastolic over 120 — seek emergency care.
High blood pressure damages arteries and increases risk of heart attack, stroke, and kidney failure.""",
        "source": "AHA/ACC 2023", "category": "blood_pressure"
    },
    {
        "content": """Exercise recommendations for high blood pressure (AHA 2023):
- Aerobic exercise (walking, jogging, cycling) 30 minutes/day, 5 days/week reduces systolic BP by 5–8 mmHg.
- Pranayama (yogic breathing) 20 minutes daily — specifically Anulom Vilom and Bhramari — reduces BP naturally.
- Avoid heavy weight lifting and Valsalva maneuver (breath-holding during exertion) as it spikes BP.
- Swimming is the most BP-friendly cardio — reduces systolic by 9 mmHg over 12 weeks.
- Tai Chi 60 minutes/week reduces systolic by 7 mmHg in hypertensive patients.
- DASH diet combined with 150 minutes/week moderate exercise reduces BP medication need by 30%.""",
        "source": "AHA Exercise Guidelines 2023", "category": "bp_exercise"
    },

    # CHOLESTEROL
    {
        "content": """Cholesterol Reference Ranges (ACC/AHA 2023):
Total Cholesterol: Desirable < 200 mg/dL, Borderline High 200–239 mg/dL, High ≥ 240 mg/dL.
LDL (bad cholesterol): Optimal < 100 mg/dL, Near Optimal 100–129, Borderline High 130–159, High 160–189, Very High ≥ 190.
HDL (good cholesterol): Low (risk factor) < 40 mg/dL in men, < 50 in women. High (protective) ≥ 60 mg/dL.
Triglycerides: Normal < 150 mg/dL, Borderline High 150–199, High 200–499, Very High ≥ 500.
High LDL and low HDL dramatically increase risk of coronary artery disease and stroke.""",
        "source": "ACC/AHA 2023", "category": "cholesterol"
    },
    {
        "content": """Exercise recommendations for high cholesterol (ACC/AHA 2023):
- Aerobic exercise 40–60 minutes/day at moderate intensity raises HDL by 3–6 mg/dL.
- Running or jogging 30 minutes 5x/week reduces LDL by 10% over 8 weeks.
- HIIT (High Intensity Interval Training) 3x/week reduces triglycerides by 25–30%.
- Yoga (Vinyasa flow) 45 minutes 3x/week improves lipid profile and reduces stress-induced cholesterol.
- Resistance training 2x/week complements cardio for LDL reduction.
- Avoid trans fats, increase omega-3 (fatty fish, flaxseed, walnuts) — reduces triglycerides by 20–30%.""",
        "source": "ACC/AHA Exercise Guidelines 2023", "category": "cholesterol_exercise"
    },

    # BMI / WEIGHT
    {
        "content": """BMI Classification (WHO):
Underweight: BMI < 18.5. Normal weight: 18.5–24.9. Overweight: 25–29.9.
Obese Class I: 30–34.9. Obese Class II: 35–39.9. Obese Class III: ≥ 40.
Obesity significantly increases risk of type 2 diabetes, hypertension, sleep apnea, and cardiovascular disease.
For South Asian populations, WHO recommends lower cutoffs: overweight ≥ 23, obese ≥ 27.5.""",
        "source": "WHO BMI Guidelines", "category": "bmi"
    },
    {
        "content": """Exercise for weight management and obesity (WHO 2023):
- 150–300 minutes of moderate-intensity aerobic activity per week for substantial health benefits.
- Brisk walking burns ~300 calories/hour. Running burns ~600 calories/hour.
- Surya Namaskar (12 rounds) burns approximately 140 calories and takes 15 minutes.
- Skipping rope 20 minutes burns ~220 calories and improves cardiovascular fitness rapidly.
- Strength training 3x/week increases resting metabolic rate, aiding long-term weight loss.
- Combine aerobic + strength for maximum fat loss and muscle preservation.""",
        "source": "WHO Physical Activity Guidelines 2023", "category": "weight_exercise"
    },

    # HEMOGLOBIN / ANEMIA
    {
        "content": """Hemoglobin Reference Ranges (WHO):
Men: Normal 13.5–17.5 g/dL. Women: Normal 12.0–15.5 g/dL.
Mild anemia: Men < 13, Women < 12. Moderate: 8–10.9. Severe: < 8 g/dL.
Symptoms: fatigue, weakness, shortness of breath, pale skin, dizziness.
Iron deficiency is the most common cause; also B12, folate deficiency.""",
        "source": "WHO Anemia Guidelines", "category": "hemoglobin"
    },
    {
        "content": """Exercise and lifestyle for anemia/low hemoglobin:
- Avoid high-intensity exercise during severe anemia — it increases oxygen demand beyond capacity.
- Light yoga (Pranayama, Shavasana) improves oxygen circulation and is safe for anemic patients.
- Gentle walking 20–30 minutes daily maintains fitness without overloading the cardiovascular system.
- Iron-rich diet: spinach, lentils, red meat, fortified cereals. Pair with Vitamin C to enhance absorption.
- Avoid tea/coffee within 1 hour of iron-rich meals as tannins block absorption.
- Once hemoglobin normalizes, gradually reintroduce moderate aerobic exercise.""",
        "source": "WHO Anemia Management 2023", "category": "hemoglobin_exercise"
    },

    # CREATININE / KIDNEY
    {
        "content": """Creatinine and Kidney Function Reference Ranges:
Serum Creatinine — Men: Normal 0.74–1.35 mg/dL. Women: Normal 0.59–1.04 mg/dL.
eGFR (Kidney function): Normal ≥ 90 mL/min/1.73m². Mild CKD: 60–89. Moderate: 30–59. Severe: 15–29. Kidney failure: < 15.
High creatinine indicates impaired kidney filtration. Causes: dehydration, kidney disease, high protein diet.""",
        "source": "KDIGO Clinical Practice Guidelines 2023", "category": "kidney"
    },
    {
        "content": """Exercise recommendations for elevated creatinine / kidney issues:
- Moderate-intensity exercise (walking, yoga, cycling) is safe and beneficial for CKD stages 1–3.
- Avoid extremely high-protein diets and creatine supplements — increases creatinine load.
- Hydration is critical: 8–10 glasses of water/day helps flush creatinine.
- Yoga 30 minutes daily reduces kidney inflammation markers in CKD patients.
- Avoid NSAIDs (ibuprofen, naproxen) — they reduce kidney blood flow.
- Swimming is ideal for CKD patients as it's low-impact and improves cardiovascular health.""",
        "source": "KDIGO Exercise in CKD 2023", "category": "kidney_exercise"
    },
]


def build_vectorstore() -> Chroma:
    """Build or load ChromaDB vector store from embedded guidelines."""
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )

    if os.path.exists(CHROMA_DIR) and os.listdir(CHROMA_DIR):
        print("[RAG] Loading existing ChromaDB...")
        return Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)

    print("[RAG] Building ChromaDB from medical guidelines...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = []
    for item in MEDICAL_GUIDELINES:
        chunks = splitter.split_text(item["content"])
        for chunk in chunks:
            docs.append(Document(
                page_content=chunk,
                metadata={"source": item["source"], "category": item["category"]}
            ))

    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=CHROMA_DIR
    )
    vectorstore.persist()
    print(f"[RAG] Built vectorstore with {len(docs)} chunks.")
    return vectorstore


def retrieve_guidelines(vectorstore: Chroma, query: str, k: int = 4) -> str:
    """Retrieve relevant medical guidelines for a given query."""
    results = vectorstore.similarity_search(query, k=k)
    combined = "\n\n".join([
        f"[{doc.metadata.get('source', 'Medical Guidelines')}]\n{doc.page_content}"
        for doc in results
    ])
    return combined
