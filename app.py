"""Study Buddy API. Run with: uvicorn app:app --reload"""
from typing import Literal
from pathlib import Path
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from utils import db, gemini, quiz, rag, study_tools
import json, io

app = FastAPI(title="Study Buddy")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://study-buddy-frontend-git-main-hooriyakhan-dev.vercel.app",
        "https://study-buddy-frontend-chi.vercel.app",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
db.init()

class QuizIn(BaseModel):
    topic: str = Field(min_length=2, max_length=150)
    difficulty: Literal["Easy", "Medium", "Hard"]
    count: int = Field(ge=1, le=15)
    document_id: int | None = None
class AnswerIn(BaseModel):
    index: int = Field(ge=0)
    choice: int = Field(ge=0, le=3)
class TextIn(BaseModel):
    text: str = Field(min_length=2, max_length=2000)
class DocumentAction(BaseModel):
    document_id: int
class QAIn(BaseModel):
    document_id: int
    question: str = Field(min_length=2, max_length=1500)

def clean(text):
    if len(text.strip()) < 2: raise HTTPException(422, "Please type at least 2 characters.")
    return text.strip()

def call_ai(prompt, as_json=False):
    try: return gemini.ask(prompt, as_json)
    except RuntimeError as e: raise HTTPException(500, str(e))
    except Exception as e:
        print("Gemini error:", e)
        message = str(e).lower()
        if "503" in message or "unavailable" in message or "high demand" in message:
            raise HTTPException(503, "Gemini is temporarily busy. Study Buddy retried the request; please try again shortly.")
        if "429" in message or "resource_exhausted" in message:
            raise HTTPException(429, "Gemini free-tier usage limit reached. Please wait before trying again.")
        raise HTTPException(502, "Gemini request failed. Check your API key, model, internet and quota (see backend terminal).")

def document_or_404(document_id):
    doc = db.get_document(document_id)
    if not doc: raise HTTPException(404, "Uploaded study material not found. Please upload it again.")
    return doc

@app.get("/api/health")
def health(): return {"status":"ok", "app":"Study Buddy"}

@app.post("/api/documents")
async def upload_document(file: UploadFile = File(...)):
    name = Path(file.filename or "study-material").name
    suffix = Path(name).suffix.lower()
    raw = await file.read()
    if len(raw) > 12 * 1024 * 1024: raise HTTPException(413, "File is too large. Maximum size is 12 MB.")
    try:
        if suffix == ".pdf":
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(raw))
            content = "\n".join(page.extract_text() or "" for page in reader.pages)
        elif suffix == ".txt": content = raw.decode("utf-8-sig")
        elif suffix == ".docx":
            from docx import Document
            doc = Document(io.BytesIO(raw))
            paragraphs = [x.text for x in doc.paragraphs]
            tables = [" | ".join(cell.text for cell in row.cells) for table in doc.tables for row in table.rows]
            content = "\n".join(paragraphs + tables)
        else: raise HTTPException(415, "Supported formats: PDF, TXT and DOCX.")
    except HTTPException: raise
    except Exception as e: raise HTTPException(400, f"Could not read this file: {e}")
    content = content.strip()
    if len(content) < 40: raise HTTPException(400, "No readable text found. Scanned/image-only PDFs are not supported yet.")
    if len(content) > 150000: content = content[:150000]
    doc_id = db.add_document(name, content)
    try:
        chunk_count = rag.index_document(doc_id, name, content)
        db.set_document_index_status(doc_id, True, chunk_count)
        message = f"Material uploaded, split into {chunk_count} chunks, embedded and indexed in Pinecone. RAG search is ready."
        rag_indexed = True
    except Exception as e:
        import traceback
        traceback.print_exc()
        print("RAG indexing error:", e)
        db.set_document_index_status(doc_id, False, 0, f"{type(e).__name__}: {e}")
        message = "File saved in Study Buddy, but vector indexing did not finish. Check Pinecone/Gemini settings in backend/.env, then upload this file again."
        rag_indexed = False
    return {"id":doc_id,"name":name,"characters":len(content),"chunks":db.get_document(doc_id)["chunk_count"],"rag_indexed":rag_indexed,"message":message}

@app.get("/api/documents")
def list_documents(): return db.documents()

@app.delete("/api/documents/{document_id}")
def remove_document(document_id: int):
    doc = document_or_404(document_id)
    if doc.get("indexed"):
        try:
            rag.delete_document_vectors(document_id, doc.get("chunk_count", 0))
        except Exception as e:
            print("Pinecone delete warning:", e)
    db.delete_document(document_id)
    return {"ok":True}

@app.post("/api/documents/summary")
def summarize(body: DocumentAction):
    doc = document_or_404(body.document_id)
    return {"text":call_ai(gemini.summary_prompt(doc["name"],doc["content"]))}

@app.post("/api/documents/flashcards")
def flashcards(body: DocumentAction):
    doc = document_or_404(body.document_id)
    raw = call_ai(gemini.flashcards_prompt(doc["name"],doc["content"]), True)
    try:
        cards = json.loads(raw)
        cards = [{"front":str(c["front"]),"back":str(c["back"])} for c in cards if c.get("front") and c.get("back")][:20]
        if not cards: raise ValueError()
    except Exception: raise HTTPException(502,"Gemini returned flashcards in an invalid format. Please try again.")
    return {"cards":cards}

@app.post("/api/documents/ask")
def ask_document(body: QAIn):
    doc = document_or_404(body.document_id)
    if not doc.get("indexed"):
        raise HTTPException(409, "This file is saved, but its Pinecone vector index is not ready. Check backend/.env and upload it again.")
    try:
        answer_text = study_tools.answer_with_retrieval_tool(body.document_id, clean(body.question))
        return {"text": answer_text, "source": doc["name"], "method": "LangChain tool calling + Pinecone RAG"}
    except RuntimeError as e:
        raise HTTPException(503, str(e))
    except Exception as e:
        print("RAG Q&A error:", e)
        raise HTTPException(502, "Could not search the uploaded material. Check Gemini/Pinecone settings and try again.")

@app.post("/api/quiz")
def new_quiz(body: QuizIn):
    topic = clean(body.topic); material = None
    if body.document_id:
        doc = document_or_404(body.document_id)
        if not doc.get("indexed"):
            raise HTTPException(409, "This file is not indexed in Pinecone yet. Check backend/.env and upload it again.")
        try:
            material = rag.retrieve_document_context(body.document_id, topic, k=7)
        except Exception as e:
            print("RAG quiz retrieval error:", e)
            raise HTTPException(502, "Could not retrieve relevant study chunks from Pinecone.")
        if not material:
            raise HTTPException(404, "No relevant passages found in this document for that topic. Try a topic from the uploaded material.")
    text = call_ai(gemini.quiz_prompt(topic, body.difficulty, body.count, material), True)
    try: questions = quiz.parse_quiz(text, body.count)
    except ValueError as e: raise HTTPException(502, str(e))
    public = [{"question":q["question"],"options":q["options"]} for q in questions]
    return {"id":db.create(topic,body.difficulty,questions),"questions":public}

@app.post("/api/quiz/{quiz_id}/answer")
def answer(quiz_id: int, body: AnswerIn):
    row = db.get(quiz_id)
    if not row or body.index >= len(row["questions"]): raise HTTPException(404,"Question not found. Start a new quiz.")
    answers,q=row["answers"],row["questions"][body.index]
    answers.setdefault(str(body.index),body.choice)
    result=quiz.score(row["questions"],answers); done=len(answers)==len(row["questions"])
    db.save(quiz_id,answers,result["percent"] if done else None)
    review=[{**item,"chosen":answers[str(i)]} for i,item in enumerate(row["questions"])] if done else None
    return {"correct":answers[str(body.index)]==q["answer"],"answer":q["answer"],"explanation":q["explanation"],"result":result if done else None,"review":review}

@app.post("/api/tutor")
def tutor(body: TextIn): return {"text":call_ai(gemini.tutor_prompt(clean(body.text)))}
@app.post("/api/notes")
def notes(body: TextIn): return {"text":call_ai(gemini.notes_prompt(clean(body.text)))}
@app.get("/api/rag/status")
def rag_status(): return rag.status()

@app.get("/api/history")
def history(): return db.history()
