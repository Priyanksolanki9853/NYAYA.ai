import os
import io
import json
import random
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from pinecone import Pinecone
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from pypdf import PdfReader

from rag_utils import (
    ConstitutionKnowledgeBase,
    hybrid_retrieve,
    load_bns_data,
    retrieve_bns,
)

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. Setup Local Knowledge Base (Exact + BM25) and Pinecone + Embeddings
kb = ConstitutionKnowledgeBase()
BNS_DATA = load_bns_data()

index = None
embeddings = None
try:
    if PINECONE_API_KEY:
        pc = Pinecone(api_key=PINECONE_API_KEY)
        index = pc.Index("samvidhan-index")
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
        DB_STATUS = True
    else:
        raise RuntimeError("PINECONE_API_KEY not set")
except Exception:
    print("⚠️ Pinecone offline. Using Local Hybrid RAG (Exact + BM25) Mode.")
    DB_STATUS = False

# 2. Separate factual low-temp LLM for RAG/Analysis and creative LLM for Quiz/Glossary
rag_llm = ChatGroq(
    temperature=0.1,
    model_name="llama-3.3-70b-versatile",
    groq_api_key=GROQ_API_KEY,
)

creative_llm = ChatGroq(
    temperature=0.6,
    model_name="llama-3.3-70b-versatile",
    groq_api_key=GROQ_API_KEY,
)


def _strip_json_fences(content: str) -> str:
    content = content.strip()
    if "```json" in content:
        return content.split("```json")[1].split("```")[0].strip()
    if "```" in content:
        return content.split("```")[1].split("```")[0].strip()
    return content


@app.get("/")
def read_root():
    return {"status": "active", "message": "Samvidhan AI Backend is running"}


# --- AI GLOSSARY ENDPOINT ---
@app.get("/glossary")
async def get_glossary():
    categories = [
        "Constitutional Writs",
        "Latin Legal Maxims",
        "Criminal Law Terms",
        "Civil Procedure",
        "Corporate Law",
        "Human Rights",
    ]
    selected_cat = random.choice(categories)

    prompt = f"""
    Generate 3 unique, random, and slightly complex legal terms related to '{selected_cat}' in Indian Law.
    Return ONLY a valid JSON array of objects. Do not write anything else.
    Format:
    [
        {{"term": "Term Name", "desc": "A simple 1-sentence definition for a layperson."}},
        {{"term": "Term Name", "desc": "Definition..."}},
        {{"term": "Term Name", "desc": "Definition..."}}
    ]
    """
    try:
        response = await creative_llm.ainvoke(prompt)
        return json.loads(_strip_json_fences(response.content))
    except Exception:
        return [
            {"term": "Amicus Curiae", "desc": "A 'friend of the court' who assists the court by offering information or advice."},
            {"term": "Suo Moto", "desc": "An action taken by a court on its own authority without a formal request."},
            {"term": "Res Judicata", "desc": "A matter that has been adjudicated by a competent court and may not be pursued further."},
        ]


# --- DAILY QUIZ ENDPOINT ---
@app.get("/daily_quiz")
async def get_daily_quiz():
    topics = [
        "Fundamental Rights (Article 12-35)",
        "Directive Principles of State Policy",
        "The President of India's Powers",
        "New Bharatiya Nyaya Sanhita (BNS) changes",
        "Cyber Law and IT Act 2000",
        "Consumer Protection Rights",
        "Right to Information (RTI)",
        "Famous Supreme Court Judgments",
        "Arrest and Bail Procedures",
        "Women's Rights in India",
    ]
    selected_topic = random.choice(topics)

    prompt = f"""
    Generate 1 unique, challenging multiple-choice question about Indian Law.
    Topic Focus: {selected_topic}
    
    Return ONLY valid JSON in this format:
    {{
        "question": "The question text here?",
        "options": ["Option A", "Option B", "Option C", "Option D"],
        "correct_index": 0,
        "explanation": "Short explanation of why."
    }}
    """
    try:
        response = await creative_llm.ainvoke(prompt)
        return json.loads(_strip_json_fences(response.content))
    except Exception:
        return {
            "question": "Which Article of the Indian Constitution abolishes Untouchability?",
            "options": ["Article 16", "Article 17", "Article 18", "Article 23"],
            "correct_index": 1,
            "explanation": "Article 17 explicitly abolishes untouchability.",
        }


# --- PDF ANALYSIS ENDPOINT ---
@app.post("/analyze_pdf")
async def analyze_pdf(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        pdf_file = io.BytesIO(contents)
        reader = PdfReader(pdf_file)

        text = ""
        for page in reader.pages[:5]:
            extracted = page.extract_text() or ""
            text += extracted + "\n"

        if not text.strip():
            return {"result": "⚠️ I couldn't read any text from this PDF. It might be an image scan.", "source": "System"}

        prompt = f"""
        You are an expert Legal Analyst.
        TASK: Analyze this uploaded legal document text strictly based on what appears in the document.
        DOCUMENT CONTENT: {text[:6000]}
        OUTPUT FORMAT:
        1. **Document Type:** (e.g., Rent Agreement, Court Notice)
        2. **Core Summary:** What is this document about?
        3. **Key Dates/Deadlines:** Any important dates?
        4. **Risk Analysis:** Are there any dangerous clauses?
        """
        response = await rag_llm.ainvoke(prompt)
        return {"result": response.content, "source": f"📄 Document Analysis: {file.filename}"}

    except Exception as e:
        return {"result": f"Error analyzing PDF: {str(e)}", "source": "System Error"}


# --- SEARCH ENDPOINT ---
@app.get("/search")
async def search_law(query: str, mode: str = "constitution", lang: str = "en"):
    print(f"\n🔎 User asked: {query} [Mode: {mode}, Lang: {lang}]")

    lang_norm = lang.strip().lower()
    lang_instruction = (
        "Answer in Hindi (Devanagari script) mixed with English legal terms (Hinglish) where appropriate."
        if lang_norm == "hi"
        else "Answer in professional English."
    )

    # 1. DRAFTING
    draft_keywords = ["draft", "write", "create", "make", "format"]
    doc_keywords = ["agreement", "affidavit", "application", "petition", "contract", "deed", "notice", "letter"]
    q_lower = query.lower()
    is_drafting = mode == "drafter" or (
        any(word in q_lower for word in draft_keywords)
        and any(doc in q_lower for doc in doc_keywords)
    )

    if is_drafting:
        prompt = f"""
        You are an expert Legal Drafter.
        Task: Create a formal Indian Legal Document based on: "{query}"
        Language: {lang_instruction}
        Guidelines: Use proper legal placeholders [NAME], [DATE]. Format clearly.
        """
        response = await rag_llm.ainvoke(prompt)
        return {"result": response.content, "source": "✨ AI Legal Drafter"}

    # 2. AI JUDGE
    if mode == "judge":
        prompt = f"""
        You are a Senior Indian Judge.
        SCENARIO: "{query}"
        TASK: Analyze under BNS/BNSS. Be objective and cite applicable provisions carefully without inventing non-existent sections.
        LANGUAGE: {lang_instruction}
        OUTPUT: Offense Identification, Verdict Prediction, Bail Status, Next Steps.
        """
        response = await rag_llm.ainvoke(prompt)
        return {"result": response.content, "source": "🧑‍⚖️ Virtual Judge AI"}

    # 3. SUMMARIZER
    if mode == "summarizer":
        prompt = f"""
        You are a Legal Summarizer.
        TEXT: "{query}"
        TASK: Summarize this legal text/judgment into 5 bullet points strictly grounded in the provided text.
        LANGUAGE: {lang_instruction}
        """
        response = await rag_llm.ainvoke(prompt)
        return {"result": response.content, "source": "📄 Case Summarizer"}

    # 4. SIMPLIFIER
    if mode == "simplify":
        prompt = f"""
        You are a Legal Translator.
        TASK: Simplify this legal text into plain language without altering its legal meaning.
        TEXT: "{query}"
        LANGUAGE: {lang_instruction}
        """
        response = await rag_llm.ainvoke(prompt)
        return {"result": response.content, "source": "📄 Legal Simplifier"}

    # 5. GROUNDED HYBRID SEARCH (RAG)
    context_text = ""
    sources = []

    if mode == "constitution":
        matches = hybrid_retrieve(
            query=query,
            kb=kb,
            pinecone_index=index if DB_STATUS else None,
            embeddings=embeddings if DB_STATUS else None,
            top_k=3,
            min_vector_score=0.30,
        )
        for match in matches:
            context_text += match["text"] + "\n\n"
            sources.append(match["id"])

    elif mode == "bns":
        bns_hits = retrieve_bns(query, BNS_DATA, top_k=3)
        for item in bns_hits:
            context_text += (
                f"Topic: {item['topic']} | Old IPC: {item['ipc']} -> New BNS: {item['bns']}. "
                f"{item['desc']}\n"
            )
            sources.append(f"BNS {item['bns']}")

    if not sources:
        sources.append("Legal AI Knowledge Base")

    prompt = f"""
    You are Samvidhan AI, an Indian Legal Advisor.
    QUERY: {query}
    CONTEXT:
    {context_text.strip() if context_text.strip() else "No verified statutory context retrieved."}
    LANGUAGE: {lang_instruction}
    INSTRUCTIONS:
    1. Base your answer primarily on the verified CONTEXT above and explicitly cite the Article or BNS/IPC section numbers present in CONTEXT.
    2. Do NOT invent Article or Section numbers that contradict or are absent from CONTEXT.
    3. If the CONTEXT does not contain enough information to answer completely, state what is missing clearly before offering cautious general guidance.
    """

    try:
        response = await rag_llm.ainvoke(prompt)
        return {"result": response.content, "source": f"Source: {', '.join(sources)}"}
    except Exception as e:
        return {"result": f"System Error: {str(e)}", "source": "System"}
