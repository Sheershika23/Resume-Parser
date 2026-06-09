from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from openai import OpenAI
from dotenv import load_dotenv
import json
import os
import io

load_dotenv()  # reads OPENAI_API_KEY from .env

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY not set — add it to backend/.env")

client = OpenAI(api_key=OPENAI_API_KEY)

# Optional PDF/DOCX support
try:
    import pdfplumber
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False

try:
    from docx import Document
    DOCX_SUPPORT = True
except ImportError:
    DOCX_SUPPORT = False

app = FastAPI(title="Resume Parser API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── JSON Schema for structured output ──────────────────────────────────────────
RESUME_SCHEMA = {
    "name": "resume_data",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "personal_info": {
                "type": "object",
                "properties": {
                    "full_name":  {"type": "string"},
                    "email":      {"type": ["string", "null"]},
                    "phone":      {"type": ["string", "null"]},
                    "location":   {"type": ["string", "null"]},
                    "linkedin":   {"type": ["string", "null"]},
                    "github":     {"type": ["string", "null"]},
                    "portfolio":  {"type": ["string", "null"]}
                },
                "required": ["full_name", "email", "phone", "location", "linkedin", "github", "portfolio"],
                "additionalProperties": False
            },
            "summary": {"type": ["string", "null"]},
            "skills": {
                "type": "object",
                "properties": {
                    "technical":    {"type": "array", "items": {"type": "string"}},
                    "soft":         {"type": "array", "items": {"type": "string"}},
                    "languages":    {"type": "array", "items": {"type": "string"}},
                    "frameworks":   {"type": "array", "items": {"type": "string"}},
                    "tools":        {"type": "array", "items": {"type": "string"}}
                },
                "required": ["technical", "soft", "languages", "frameworks", "tools"],
                "additionalProperties": False
            },
            "experience": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "company":          {"type": "string"},
                        "role":             {"type": "string"},
                        "start_date":       {"type": ["string", "null"]},
                        "end_date":         {"type": ["string", "null"]},
                        "is_current":       {"type": "boolean"},
                        "location":         {"type": ["string", "null"]},
                        "responsibilities": {"type": "array", "items": {"type": "string"}},
                        "achievements":     {"type": "array", "items": {"type": "string"}}
                    },
                    "required": ["company", "role", "start_date", "end_date",
                                 "is_current", "location", "responsibilities", "achievements"],
                    "additionalProperties": False
                }
            },
            "education": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "institution": {"type": "string"},
                        "degree":      {"type": ["string", "null"]},
                        "field":       {"type": ["string", "null"]},
                        "start_date":  {"type": ["string", "null"]},
                        "end_date":    {"type": ["string", "null"]},
                        "gpa":         {"type": ["string", "null"]},
                        "honors":      {"type": "array", "items": {"type": "string"}}
                    },
                    "required": ["institution", "degree", "field", "start_date", "end_date", "gpa", "honors"],
                    "additionalProperties": False
                }
            },
            "certifications": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name":          {"type": "string"},
                        "issuer":        {"type": ["string", "null"]},
                        "date":          {"type": ["string", "null"]},
                        "expiry":        {"type": ["string", "null"]},
                        "credential_id": {"type": ["string", "null"]}
                    },
                    "required": ["name", "issuer", "date", "expiry", "credential_id"],
                    "additionalProperties": False
                }
            },
            "projects": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name":        {"type": "string"},
                        "description": {"type": ["string", "null"]},
                        "tech_stack":  {"type": "array", "items": {"type": "string"}},
                        "url":         {"type": ["string", "null"]}
                    },
                    "required": ["name", "description", "tech_stack", "url"],
                    "additionalProperties": False
                }
            },
            "languages": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "language":    {"type": "string"},
                        "proficiency": {"type": ["string", "null"]}
                    },
                    "required": ["language", "proficiency"],
                    "additionalProperties": False
                }
            },
            "total_years_experience": {"type": ["number", "null"]},
            "seniority_level": {
                "type": ["string", "null"],
                "enum": ["Intern", "Junior", "Mid-level", "Senior", "Lead", "Principal", "Executive", None]
            }
        },
        "required": [
            "personal_info", "summary", "skills", "experience", "education",
            "certifications", "projects", "languages",
            "total_years_experience", "seniority_level"
        ],
        "additionalProperties": False
    }
}

# ── Text extraction helpers ────────────────────────────────────────────────────
def extract_text_from_pdf(file_bytes: bytes) -> str:
    if not PDF_SUPPORT:
        raise HTTPException(400, "PDF support not installed. Run: pip install pdfplumber")
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)

def extract_text_from_docx(file_bytes: bytes) -> str:
    if not DOCX_SUPPORT:
        raise HTTPException(400, "DOCX support not installed. Run: pip install python-docx")
    doc = Document(io.BytesIO(file_bytes))
    return "\n".join(p.text for p in doc.paragraphs)

# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "pdf_support": PDF_SUPPORT, "docx_support": DOCX_SUPPORT}


@app.post("/parse")
async def parse_resume(
    file: UploadFile = File(None),
    text: str = None,
):
    # ── Extract raw text ──────────────────────────────────────────────────────
    resume_text = ""
    if file:
        raw = await file.read()
        fname = (file.filename or "").lower()
        if fname.endswith(".pdf"):
            resume_text = extract_text_from_pdf(raw)
        elif fname.endswith(".docx"):
            resume_text = extract_text_from_docx(raw)
        else:
            resume_text = raw.decode("utf-8", errors="ignore")
    elif text:
        resume_text = text
    else:
        raise HTTPException(400, "Provide either a file upload or text")

    if not resume_text.strip():
        raise HTTPException(400, "Could not extract any text from the provided input")

    # ── Call OpenAI with structured output ────────────────────────────────────
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an expert resume parser. Extract ALL information from the resume "
                        "as accurately as possible. Follow the JSON schema strictly. "
                        "For missing fields use null. For lists with no items use empty arrays."
                    )
                },
                {
                    "role": "user",
                    "content": f"Parse this resume:\n\n{resume_text[:12000]}"
                }
            ],
            response_format={
                "type": "json_schema",
                "json_schema": RESUME_SCHEMA
            },
            temperature=0,
        )
    except Exception as e:
        raise HTTPException(500, f"OpenAI API error: {str(e)}")

    parsed = json.loads(response.choices[0].message.content)

    return JSONResponse({
        "success": True,
        "data": parsed,
        "usage": {
            "prompt_tokens":     response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens":      response.usage.total_tokens,
        },
        "model": response.model,
        "raw_text_length": len(resume_text)
    })


@app.get("/schema")
def get_schema():
    return RESUME_SCHEMA
