import html
import os
import tempfile
import time
from pathlib import Path

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

# --- Page Config ---
st.set_page_config(
    page_title="DocuPulse AI | Document Intelligence",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_NAME = "gemini-3.5-flash-lite"
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PREFERRED_PDF_NAME = "genai_rag_sample_guide.pdf"


def find_sample_pdf() -> Path | None:
    """Finds the preferred sample PDF, or falls back to any PDF inside data/."""
    if not DATA_DIR.exists():
        return None
    preferred = DATA_DIR / PREFERRED_PDF_NAME
    if preferred.is_file():
        return preferred
    pdfs = sorted(
        p for p in DATA_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"
    )
    return pdfs[0] if pdfs else None


# --- Custom CSS: High-Contrast Enterprise UI (Dark-Theme Safe) ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Main light canvas */
    .stApp, [data-testid="stAppViewContainer"] {
        background: #f4f7fb !important;
        color: #0f172a !important;
    }

    /* Dark navy top bar so white Streamlit toolbar icons are crisp & visible */
    header[data-testid="stHeader"] {
        background: #0b1f3a !important;
        border-bottom: 1px solid rgba(255, 255, 255, 0.14);
        height: 3.1rem;
    }
    header[data-testid="stHeader"] button,
    header[data-testid="stHeader"] a,
    header[data-testid="stHeader"] span,
    header[data-testid="stHeader"] svg {
        color: #f8fafc !important;
        fill: #f8fafc !important;
    }
    footer { visibility: hidden; }

    .block-container {
        max-width: 1080px;
        padding-top: 4rem;
        padding-bottom: 6rem;
        padding-left: 1.5rem;
        padding-right: 1.5rem;
    }

    /* Force readable dark text for main-area Markdown & labels */
    section[data-testid="stMain"] p,
    section[data-testid="stMain"] li,
    section[data-testid="stMain"] h1,
    section[data-testid="stMain"] h2,
    section[data-testid="stMain"] h3,
    section[data-testid="stMain"] h4,
    section[data-testid="stMain"] label {
        color: #0f172a !important;
    }

    /* Top Brand Navigation Bar */
    .topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 0.7rem 1.25rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .brand-left {
        display: flex;
        align-items: center;
        gap: 0.6rem;
    }
    .brand-logo {
        width: 30px;
        height: 30px;
        border-radius: 8px;
        background: linear-gradient(135deg, #1d4ed8 0%, #0ea5e9 100%);
        color: #ffffff;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.95rem;
        font-weight: 800;
    }
    .brand-name {
        font-size: 1.05rem;
        font-weight: 800;
        color: #0f172a;
        letter-spacing: -0.02em;
    }
    .brand-tag {
        font-size: 0.7rem;
        font-weight: 600;
        color: #1d4ed8;
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        padding: 0.12rem 0.5rem;
        border-radius: 999px;
    }
    .nav-links {
        display: flex;
        gap: 1.15rem;
        font-size: 0.84rem;
        font-weight: 600;
        color: #64748b;
    }
    .nav-active {
        color: #1d4ed8;
        border-bottom: 2px solid #1d4ed8;
        padding-bottom: 0.14rem;
    }

    /* Compact Hero Banner (keep white text inside hero) */
    .hero-wrap {
        background: linear-gradient(135deg, #0b1f3a 0%, #102e5c 55%, #1d4ed8 100%);
        border-radius: 16px;
        padding: 1.4rem 1.7rem;
        color: #ffffff !important;
        margin-bottom: 0.95rem;
        box-shadow: 0 10px 26px rgba(11, 31, 58, 0.16);
    }
    .hero-eyebrow {
        display: inline-block;
        font-size: 0.7rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #bae6fd !important;
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(186, 230, 253, 0.35);
        border-radius: 999px;
        padding: 0.2rem 0.65rem;
        margin-bottom: 0.5rem;
    }
    .hero-heading {
        font-size: 1.7rem;
        font-weight: 800;
        line-height: 1.18;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
        color: #ffffff !important;
    }
    section[data-testid="stMain"] .hero-wrap p.hero-desc {
        font-size: 0.9rem;
        color: #dbeafe !important;
        max-width: 720px;
        line-height: 1.45;
        margin: 0 0 0.95rem 0;
    }

    /* KPI Pills */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.6rem;
    }
    .kpi-pill {
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.2);
        border-radius: 10px;
        padding: 0.55rem 0.8rem;
    }
    .kpi-label {
        font-size: 0.68rem;
        color: #bfdbfe !important;
        font-weight: 500;
    }
    .kpi-val {
        font-size: 0.84rem;
        font-weight: 700;
        color: #ffffff !important;
    }

    /* Crisp Tabs */
    button[data-baseweb="tab"] {
        color: #475569 !important;
        font-weight: 600 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #1d4ed8 !important;
    }

    /* Document Summary Card */
    .doc-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 5px solid #1d4ed8;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
    }
    .doc-header {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        margin-bottom: 0.4rem;
    }
    .doc-title {
        font-size: 0.98rem;
        font-weight: 700;
        color: #0f172a;
    }
    .doc-sub {
        font-size: 0.8rem;
        color: #64748b;
        margin-bottom: 0.5rem;
    }
    .doc-preview {
        font-size: 0.83rem;
        color: #334155;
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.55rem 0.8rem;
        line-height: 1.45;
    }
    .doc-hint {
        font-size: 0.78rem;
        color: #475569;
        margin-top: 0.5rem;
    }

    .badge-green {
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        font-size: 0.74rem;
        font-weight: 700;
        color: #166534;
        background: #dcfce7;
        border: 1px solid #86efac;
        border-radius: 999px;
        padding: 0.18rem 0.65rem;
    }
    .badge-amber {
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        font-size: 0.74rem;
        font-weight: 700;
        color: #92400e;
        background: #fef3c7;
        border: 1px solid #fcd34d;
        border-radius: 999px;
        padding: 0.18rem 0.65rem;
    }

    /* Quick Prompt Buttons */
    div[data-testid="stHorizontalBlock"] .stButton > button {
        background: #ffffff !important;
        color: #0f172a !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 10px;
        font-size: 0.82rem;
        font-weight: 600;
        padding: 0.5rem 0.75rem;
        text-align: left;
    }
    div[data-testid="stHorizontalBlock"] .stButton > button:hover {
        border-color: #1d4ed8 !important;
        color: #1d4ed8 !important;
        background: #eff6ff !important;
    }

    /* FIX: Chat Message Bubbles (High-Contrast Dark Text on Light Cards) */
    [data-testid="stChatMessage"] {
        background: #ffffff !important;
        border: 1px solid #e2e8f0 !important;
        border-radius: 14px !important;
        padding: 0.9rem 1.1rem !important;
        margin-bottom: 0.75rem !important;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04) !important;
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background: #eff6ff !important;
        border-color: #bfdbfe !important;
    }
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li,
    [data-testid="stChatMessage"] span,
    [data-testid="stChatMessage"] strong,
    [data-testid="stChatMessage"] em,
    [data-testid="stChatMessage"] td,
    [data-testid="stChatMessage"] th,
    [data-testid="stChatMessage"] div {
        color: #0f172a !important;
    }
    [data-testid="stChatMessage"] code {
        color: #1e3a8a !important;
        background: #e0e7ff !important;
        padding: 0.1rem 0.35rem;
        border-radius: 4px;
    }

    /* FIX: Expander ("View retrieved source excerpts") */
    [data-testid="stExpander"] {
        background: #ffffff !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 10px !important;
        margin-top: 0.5rem !important;
    }
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary span,
    [data-testid="stExpander"] summary p {
        color: #0f172a !important;
        font-weight: 600 !important;
    }
    [data-testid="stExpander"] summary svg {
        fill: #1d4ed8 !important;
        color: #1d4ed8 !important;
    }

    /* FIX: Bottom Chat Input Bar (No Black Strip, Crisp Dark Typing Text) */
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div {
        background: #f4f7fb !important;
        border-top: 1px solid #e2e8f0 !important;
    }
    [data-testid="stChatInput"] {
        background: #ffffff !important;
        border: 1.5px solid #cbd5e1 !important;
        border-radius: 14px !important;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.06) !important;
    }
    [data-testid="stChatInput"]:focus-within {
        border-color: #1d4ed8 !important;
        box-shadow: 0 0 0 3px rgba(29, 78, 216, 0.15) !important;
    }
    [data-testid="stChatInput"] textarea {
        color: #0f172a !important;
        caret-color: #1d4ed8 !important;
        background: #ffffff !important;
        font-size: 0.94rem !important;
    }
    [data-testid="stChatInput"] textarea::placeholder {
        color: #64748b !important;
        -webkit-text-fill-color: #64748b !important;
    }
    [data-testid="stChatInput"] button {
        background: #1d4ed8 !important;
        color: #ffffff !important;
        border-radius: 10px !important;
    }
    [data-testid="stChatInput"] button svg {
        fill: #ffffff !important;
        color: #ffffff !important;
    }

    /* Source Badges & Excerpts */
    .source-bar {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.35rem;
        margin-top: 0.55rem;
    }
    .source-text {
        font-size: 0.75rem;
        font-weight: 600;
        color: #475569 !important;
    }
    .page-chip {
        font-size: 0.72rem;
        font-weight: 700;
        color: #1d4ed8 !important;
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        border-radius: 999px;
        padding: 0.12rem 0.55rem;
    }
    .excerpt-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #1d4ed8;
        border-radius: 8px;
        padding: 0.65rem 0.85rem;
        margin-bottom: 0.5rem;
        font-size: 0.83rem;
        color: #334155 !important;
        line-height: 1.45;
    }
    .excerpt-page {
        font-size: 0.72rem;
        font-weight: 700;
        color: #1d4ed8 !important;
        margin-bottom: 0.2rem;
    }

    /* Empty State */
    .empty-box {
        background: #ffffff;
        border: 2px dashed #cbd5e1;
        border-radius: 14px;
        padding: 2rem 1.4rem;
        text-align: center;
    }

    /* Step Cards */
    .step-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.75rem;
    }
    .step-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem;
    }
    .step-num {
        font-size: 0.7rem;
        font-weight: 800;
        color: #1d4ed8;
        background: #eff6ff;
        display: inline-block;
        padding: 0.15rem 0.5rem;
        border-radius: 999px;
        margin-bottom: 0.45rem;
    }
    .step-title {
        font-size: 0.92rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 0.25rem;
    }
    .step-desc {
        font-size: 0.8rem;
        color: #64748b;
        line-height: 1.45;
    }

    /* Dark Navy Sidebar */
    section[data-testid="stSidebar"] {
        background: #0b1f3a !important;
        color: #f8fafc !important;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] h4,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] .stCaption {
        color: #e2e8f0 !important;
    }
    section[data-testid="stSidebar"] .stButton > button {
        background: rgba(255, 255, 255, 0.1) !important;
        color: #ffffff !important;
        border: 1px solid rgba(255, 255, 255, 0.22) !important;
        border-radius: 10px;
        font-weight: 600;
    }
    .sb-brand {
        font-size: 1.2rem;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 0.15rem;
    }
    .sb-sub {
        font-size: 0.78rem;
        color: #93c5fd;
        margin-bottom: 0.85rem;
    }
    .sb-spec-box {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 10px;
        padding: 0.7rem 0.85rem;
        font-size: 0.78rem;
        color: #cbd5e1;
        line-height: 1.6;
        margin-bottom: 0.85rem;
    }
    .sb-footer {
        font-size: 0.74rem;
        color: #94a3b8;
        text-align: center;
        padding-top: 0.7rem;
        border-top: 1px solid rgba(255, 255, 255, 0.12);
        margin-top: 0.9rem;
    }

    @media (max-width: 900px) {
        .kpi-grid, .step-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        .nav-links { display: none; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- Structured Output Schema ---
class RAGResponse(BaseModel):
    answer: str = Field(
        description="Clear, concise answer grounded strictly in the provided context."
    )
    found_in_context: bool = Field(
        description="True if the answer was found in the context, False otherwise."
    )


PROMPT = ChatPromptTemplate.from_template(
    """You are DocuPulse AI, a reliable document intelligence assistant.
Answer the user's question using ONLY the context below.
Use clear Markdown (short paragraphs or bullet points) when helpful.
If the answer is not in the context, say "I could not find this information in the provided document." and set found_in_context to False.

Context:
{context}

Question:
{question}
"""
)


# --- Cached Embedding Model ---
@st.cache_resource(show_spinner="Loading embedding model...")
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def build_vector_store(pdf_path: str):
    """Loads a PDF, builds a FAISS index, and returns retriever + stats + short preview."""
    embeddings = get_embeddings()
    loader = PyPDFLoader(pdf_path)
    pages = list(loader.lazy_load())

    first_text = " ".join(p.page_content.strip() for p in pages[:2] if p.page_content).strip()
    preview = " ".join(first_text.split())[:260]
    if len(" ".join(first_text.split())) > 260:
        preview += "..."

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(pages)

    batch_size = 50
    vector_store = None
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        if vector_store is None:
            vector_store = FAISS.from_documents(batch, embeddings)
        else:
            vector_store.add_documents(batch)
        time.sleep(0.15)

    return vector_store.as_retriever(search_kwargs={"k": 4}), len(pages), len(chunks), preview


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def get_api_key(sidebar_key: str) -> tuple[str | None, str]:
    """Checks sidebar input, environment variables, and Streamlit Cloud Secrets."""
    if sidebar_key.strip():
        return sidebar_key.strip(), "Sidebar Key"

    for name in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
        env_key = os.getenv(name)
        if env_key and env_key.strip():
            return env_key.strip(), f"Env · {name}"

    try:
        for name in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
            secret_key = st.secrets.get(name)
            if secret_key and str(secret_key).strip():
                return str(secret_key).strip(), f"Secrets · {name}"
    except Exception:
        pass

    return None, "Not Configured"


def ask_pdf(question: str, retriever, api_key: str):
    docs = retriever.invoke(question)
    if not docs:
        return {
            "answer": "No relevant sections were found in this PDF.",
            "source_pages": [],
            "excerpts": [],
            "error": None,
        }

    pages = sorted({doc.metadata.get("page", 0) + 1 for doc in docs if "page" in doc.metadata})
    excerpts = [
        {
            "page": doc.metadata.get("page", 0) + 1,
            "text": doc.page_content.strip()[:400]
            + ("..." if len(doc.page_content.strip()) > 400 else ""),
        }
        for doc in docs
    ]

    try:
        llm = ChatGoogleGenerativeAI(model=MODEL_NAME, api_key=api_key)
        structured_llm = llm.with_structured_output(RAGResponse)
        context = format_docs(docs)
        messages = PROMPT.invoke({"context": context, "question": question})
        response = structured_llm.invoke(messages)

        return {
            "answer": response.answer,
            "source_pages": pages if response.found_in_context else [],
            "excerpts": excerpts if response.found_in_context else [],
            "error": None,
        }
    except Exception as e:
        error_text = str(e)
        if "429" in error_text or "RESOURCE_EXHAUSTED" in error_text:
            return {
                "answer": "Free-tier API quota reached. Please wait a minute or paste your own Gemini API key in the sidebar.",
                "source_pages": [],
                "excerpts": [],
                "error": "rate_limit",
            }
        return {
            "answer": f"Unable to generate response: `{error_text}`",
            "source_pages": [],
            "excerpts": [],
            "error": "general",
        }


def render_sources(source_pages: list[int], excerpts: list[dict] | None = None):
    if source_pages:
        chips = "".join(f'<span class="page-chip">Page {p}</span>' for p in source_pages)
        st.markdown(
            f'<div class="source-bar"><span class="source-text">📌 Cited from:</span>{chips}</div>',
            unsafe_allow_html=True,
        )
    if excerpts:
        with st.expander("View retrieved source excerpts"):
            for ex in excerpts:
                safe = html.escape(ex["text"]).replace("\n", "<br>")
                st.markdown(
                    f'<div class="excerpt-card"><div class="excerpt-page">Page {ex["page"]}</div>{safe}</div>',
                    unsafe_allow_html=True,
                )


# --- Session State ---
for key, default in [
    ("messages", []),
    ("active_source", None),
    ("retriever", None),
    ("pending_question", None),
    ("doc_preview", ""),
    ("is_sample", False),
]:
    if key not in st.session_state:
        st.session_state[key] = default

sample_pdf_path = find_sample_pdf()
sample_available = sample_pdf_path is not None

# --- Branded Dark-Navy Sidebar ---
with st.sidebar:
    st.markdown('<div class="sb-brand">📘 DocuPulse AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="sb-sub">Enterprise Document Intelligence</div>', unsafe_allow_html=True)

    st.markdown(
        """
        <div class="sb-spec-box">
            <strong>• Engine:</strong> LangChain + FAISS<br>
            <strong>• Embeddings:</strong> MiniLM-L6-v2<br>
            <strong>• LLM:</strong> Gemini 3.5 Flash-Lite<br>
            <strong>• Grounding:</strong> Strict Page Citations
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### 📂 Document Source")
    uploaded_file = st.file_uploader(
        "Upload your own PDF (optional)",
        type=["pdf"],
        help="Upload a PDF to switch away from the pre-loaded sample guide.",
    )

    if sample_available:
        use_sample = st.checkbox(
            f"Use built-in PDF ({sample_pdf_path.name})",
            value=uploaded_file is None,
            disabled=uploaded_file is None,
        )
    else:
        use_sample = False
        st.caption("No built-in PDF found inside `data/`. Upload a PDF above to start.")

    st.divider()
    st.markdown("#### 🔑 API Key")
    user_api_key = st.text_input(
        "Gemini API Key (optional)",
        type="password",
        placeholder="Paste AIza... key",
        help="Overrides the server GOOGLE_API_KEY secret.",
    )
    resolved_key, key_source = get_api_key(user_api_key)
    if resolved_key:
        st.markdown(
            f'<span class="badge-green">● Connected · {html.escape(key_source)}</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="badge-amber">● Missing GOOGLE_API_KEY</span>',
            unsafe_allow_html=True,
        )

    st.divider()
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown(
        '<div class="sb-footer">Built by <strong>Ashwin Warhade</strong></div>',
        unsafe_allow_html=True,
    )

# --- Top Brand Navigation Bar ---
st.markdown(
    """
    <div class="topbar">
        <div class="brand-left">
            <div class="brand-logo">D</div>
            <div class="brand-name">DocuPulse AI</div>
            <span class="brand-tag">RAG v2.0</span>
        </div>
        <div class="nav-links">
            <span>Workspace</span>
            <span>Documents</span>
            <span>Citations</span>
            <span class="nav-active">Document AI</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Compact Hero Banner ---
st.markdown(
    """
    <div class="hero-wrap">
        <div class="hero-eyebrow">DocuPulse AI · Retrieval-Augmented Generation</div>
        <div class="hero-heading">Ask Anything Inside Your PDF.</div>
        <p class="hero-desc">
            Start chatting immediately with the pre-loaded guide below—or upload your own PDF in the sidebar to get grounded answers with exact page citations.
        </p>
        <div class="kpi-grid">
            <div class="kpi-pill">
                <div class="kpi-label">Vector Retrieval</div>
                <div class="kpi-val">⚡ FAISS Top-K (k=4)</div>
            </div>
            <div class="kpi-pill">
                <div class="kpi-label">Semantic Embeddings</div>
                <div class="kpi-val">🧠 all-MiniLM-L6-v2</div>
            </div>
            <div class="kpi-pill">
                <div class="kpi-label">Answer Generation</div>
                <div class="kpi-val">✨ Gemini 3.5 Flash-Lite</div>
            </div>
            <div class="kpi-pill">
                <div class="kpi-label">Verification Mode</div>
                <div class="kpi-val">🔒 Strictly Grounded</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Determine Active PDF ---
active_source = None
doc_label = None
pdf_path_to_load = None
is_sample_doc = False

if uploaded_file is not None and not use_sample:
    active_source = f"upload:{uploaded_file.name}:{uploaded_file.size}"
    doc_label = uploaded_file.name
    is_sample_doc = False
elif sample_available:
    active_source = f"sample:{sample_pdf_path}"
    doc_label = sample_pdf_path.name
    pdf_path_to_load = str(sample_pdf_path)
    is_sample_doc = True

if active_source and active_source != st.session_state.active_source:
    temp_path = None
    with st.spinner(f"Indexing **{doc_label}** into FAISS..."):
        try:
            if not is_sample_doc:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.getvalue())
                    temp_path = tmp.name
                pdf_path_to_load = temp_path

            retriever, num_pages, num_chunks, preview = build_vector_store(pdf_path_to_load)
            st.session_state.retriever = retriever
            st.session_state.active_source = active_source
            st.session_state.active_doc_name = doc_label
            st.session_state.num_pages = num_pages
            st.session_state.num_chunks = num_chunks
            st.session_state.doc_preview = preview
            st.session_state.is_sample = is_sample_doc
            st.session_state.messages = []
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)
    st.rerun()

# --- Tabs for Overview vs Chat ---
tab_chat, tab_arch = st.tabs(["💬 Ask Document AI", "⚙️ Pipeline & Architecture"])

with tab_arch:
    st.markdown(
        """
        <div class="step-grid">
            <div class="step-card">
                <div class="step-num">STEP 01</div>
                <div class="step-title">Document Ingestion</div>
                <div class="step-desc">PyPDFLoader extracts text page-by-page while keeping exact page numbers for citations.</div>
            </div>
            <div class="step-card">
                <div class="step-num">STEP 02</div>
                <div class="step-title">Smart Chunking</div>
                <div class="step-desc">RecursiveCharacterTextSplitter creates 1,000-char chunks with 200-char overlap.</div>
            </div>
            <div class="step-card">
                <div class="step-num">STEP 03</div>
                <div class="step-title">Vector Search</div>
                <div class="step-desc">MiniLM-L6-v2 embeddings indexed in FAISS retrieve the top 4 most relevant passages.</div>
            </div>
            <div class="step-card">
                <div class="step-num">STEP 04</div>
                <div class="step-title">Grounded Answer</div>
                <div class="step-desc">Gemini 3.5 Flash-Lite answers strictly from the retrieved passages with source links.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with tab_chat:
    if st.session_state.retriever is None:
        st.markdown(
            """
            <div class="empty-box">
                <div style="font-size:2.2rem;">📄</div>
                <h3>No document loaded yet</h3>
                <p>
                    Upload any PDF using the uploader in the left sidebar to index it and start chatting right away.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        source_tag = (
            "Pre-loaded demo file" if st.session_state.is_sample else "Uploaded file"
        )
        preview_html = (
            f'<div class="doc-preview"><strong>Inside this file:</strong> {html.escape(st.session_state.doc_preview)}</div>'
            if st.session_state.doc_preview
            else ""
        )
        switch_hint = (
            "You can continue asking questions about this pre-loaded PDF below, or upload a new PDF in the left sidebar anytime."
            if st.session_state.is_sample
            else "You are chatting with your uploaded PDF. Clear it in the sidebar to switch back to the built-in guide."
        )

        st.markdown(
            f"""
            <div class="doc-card">
                <div class="doc-header">
                    <div class="doc-title">📎 {html.escape(st.session_state.active_doc_name)}</div>
                    <span class="badge-green">● Ready · {source_tag}</span>
                </div>
                <div class="doc-sub">{st.session_state.num_pages} pages scanned · {st.session_state.num_chunks} chunks indexed in FAISS</div>
                {preview_html}
                <div class="doc-hint">💡 {switch_hint}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not st.session_state.messages:
            st.markdown("**Quick prompts to start the conversation:**")
            prompts = [
                "What is this document about? Summarize it in 5 bullets",
                "List the key concepts, terms, or steps covered",
                "What are the main conclusions or recommendations?",
            ]
            cols = st.columns(3)
            for col, text in zip(cols, prompts):
                if col.button(f"✨ {text}", use_container_width=True):
                    st.session_state.pending_question = text
                    st.rerun()

        for msg in st.session_state.messages:
            avatar = "🧑" if msg["role"] == "user" else "📘"
            with st.chat_message(msg["role"], avatar=avatar):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    render_sources(msg.get("sources", []), msg.get("excerpts", []))

# --- Always-Visible Chat Input ---
if st.session_state.retriever is not None:
    question = st.chat_input(f"Ask a question about {st.session_state.active_doc_name}...")
    if st.session_state.pending_question and not question:
        question = st.session_state.pending_question
        st.session_state.pending_question = None

    if question:
        api_key, _ = get_api_key(user_api_key)
        if not api_key:
            st.error(
                "Missing Gemini API key. Add `GOOGLE_API_KEY = \"your_key\"` under "
                "Streamlit Cloud → Manage app → Settings → Secrets, or paste one in the sidebar."
            )
            st.stop()

        st.session_state.messages.append({"role": "user", "content": question})
        with tab_chat:
            with st.chat_message("user", avatar="🧑"):
                st.markdown(question)

            with st.chat_message("assistant", avatar="📘"):
                with st.spinner("Searching document and verifying citations..."):
                    result = ask_pdf(question, st.session_state.retriever, api_key)
                st.markdown(result["answer"])
                render_sources(result["source_pages"], result["excerpts"])

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result["answer"],
                "sources": result["source_pages"],
                "excerpts": result["excerpts"],
            }
        )
