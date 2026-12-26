import html
import os
import tempfile
import time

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

SAMPLE_PDF_PATH = "data/genai_rag_sample_guide.pdf"
MODEL_NAME = "gemini-3.5-flash-lite"

# --- Custom CSS: Branded SaaS / Enterprise Product Look ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Clean light-canvas app feel */
    .stApp {
        background: #f4f7fb;
        color: #0f172a;
    }

    .block-container {
        max-width: 1120px;
        padding-top: 0.9rem;
        padding-bottom: 3rem;
    }

    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }

    /* Top Brand Navigation Bar */
    .topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 0.85rem 1.4rem;
        margin-bottom: 1.15rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    }
    .brand-left {
        display: flex;
        align-items: center;
        gap: 0.65rem;
    }
    .brand-logo {
        width: 34px;
        height: 34px;
        border-radius: 10px;
        background: linear-gradient(135deg, #1d4ed8 0%, #0ea5e9 100%);
        color: #ffffff;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.05rem;
        font-weight: 800;
        box-shadow: 0 4px 12px rgba(29, 78, 216, 0.25);
    }
    .brand-name {
        font-size: 1.12rem;
        font-weight: 800;
        color: #0f172a;
        letter-spacing: -0.02em;
    }
    .brand-tag {
        font-size: 0.72rem;
        font-weight: 600;
        color: #1d4ed8;
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        padding: 0.14rem 0.5rem;
        border-radius: 999px;
    }
    .nav-links {
        display: flex;
        gap: 1.3rem;
        font-size: 0.86rem;
        font-weight: 600;
        color: #64748b;
    }
    .nav-active {
        color: #1d4ed8;
        border-bottom: 2px solid #1d4ed8;
        padding-bottom: 0.18rem;
    }

    /* Hero Banner */
    .hero-wrap {
        background: linear-gradient(135deg, #0b1f3a 0%, #102e5c 55%, #1d4ed8 100%);
        border-radius: 18px;
        padding: 2rem 2.2rem;
        color: #ffffff;
        margin-bottom: 1.1rem;
        box-shadow: 0 14px 32px rgba(11, 31, 58, 0.18);
    }
    .hero-eyebrow {
        display: inline-block;
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #bae6fd;
        background: rgba(255, 255, 255, 0.11);
        border: 1px solid rgba(186, 230, 253, 0.35);
        border-radius: 999px;
        padding: 0.25rem 0.75rem;
        margin-bottom: 0.75rem;
    }
    .hero-heading {
        font-size: 2.05rem;
        font-weight: 800;
        line-height: 1.18;
        margin: 0 0 0.5rem 0;
        letter-spacing: -0.02em;
    }
    .hero-desc {
        font-size: 0.98rem;
        color: #dbeafe;
        max-width: 720px;
        line-height: 1.5;
        margin: 0 0 1.25rem 0;
    }

    /* Trust / Metric Pills inside Hero */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.7rem;
    }
    .kpi-pill {
        background: rgba(255, 255, 255, 0.11);
        border: 1px solid rgba(255, 255, 255, 0.18);
        border-radius: 12px;
        padding: 0.7rem 0.9rem;
        backdrop-filter: blur(6px);
    }
    .kpi-label {
        font-size: 0.72rem;
        color: #bfdbfe;
        font-weight: 500;
        margin-bottom: 0.15rem;
    }
    .kpi-val {
        font-size: 0.9rem;
        font-weight: 700;
        color: #ffffff;
    }

    /* Active Document Card */
    .doc-card {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.8rem;
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 0.95rem 1.25rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
    }
    .doc-title {
        font-size: 0.95rem;
        font-weight: 700;
        color: #0f172a;
    }
    .doc-sub {
        font-size: 0.8rem;
        color: #64748b;
    }
    .badge-green {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        font-size: 0.76rem;
        font-weight: 700;
        color: #166534;
        background: #dcfce7;
        border: 1px solid #86efac;
        border-radius: 999px;
        padding: 0.22rem 0.7rem;
    }
    .badge-amber {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        font-size: 0.76rem;
        font-weight: 700;
        color: #92400e;
        background: #fef3c7;
        border: 1px solid #fcd34d;
        border-radius: 999px;
        padding: 0.22rem 0.7rem;
    }

    /* Info & Empty State Cards */
    .white-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.4rem 1.5rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
        margin-bottom: 1rem;
    }
    .empty-box {
        background: #ffffff;
        border: 2px dashed #cbd5e1;
        border-radius: 16px;
        padding: 2.8rem 1.5rem;
        text-align: center;
        margin-top: 0.5rem;
    }
    .empty-box h3 {
        color: #0f172a;
        font-weight: 700;
        margin: 0.6rem 0 0.35rem 0;
    }
    .empty-box p {
        color: #64748b;
        font-size: 0.93rem;
        max-width: 520px;
        margin: 0 auto;
    }

    /* Source Badges & Excerpts */
    .source-bar {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.4rem;
        margin-top: 0.55rem;
    }
    .source-text {
        font-size: 0.76rem;
        font-weight: 600;
        color: #64748b;
    }
    .page-chip {
        font-size: 0.74rem;
        font-weight: 700;
        color: #1d4ed8;
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        border-radius: 999px;
        padding: 0.14rem 0.6rem;
    }
    .excerpt-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #1d4ed8;
        border-radius: 8px;
        padding: 0.7rem 0.9rem;
        margin-bottom: 0.55rem;
        font-size: 0.85rem;
        color: #334155;
        line-height: 1.5;
    }
    .excerpt-page {
        font-size: 0.74rem;
        font-weight: 700;
        color: #1d4ed8;
        margin-bottom: 0.2rem;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background: #0b1f3a;
        color: #f8fafc;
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
        background: rgba(255, 255, 255, 0.1);
        color: #ffffff;
        border: 1px solid rgba(255, 255, 255, 0.2);
        border-radius: 10px;
        font-weight: 600;
    }
    section[data-testid="stSidebar"] .stButton > button:hover {
        background: rgba(29, 78, 216, 0.75);
        border-color: #60a5fa;
    }
    .sb-brand {
        font-size: 1.25rem;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 0.2rem;
    }
    .sb-sub {
        font-size: 0.8rem;
        color: #93c5fd;
        margin-bottom: 1rem;
    }
    .sb-spec-box {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 12px;
        padding: 0.8rem 0.9rem;
        font-size: 0.8rem;
        color: #cbd5e1;
        line-height: 1.65;
        margin-bottom: 0.9rem;
    }
    .sb-footer {
        font-size: 0.76rem;
        color: #94a3b8;
        text-align: center;
        padding-top: 0.75rem;
        border-top: 1px solid rgba(255, 255, 255, 0.12);
        margin-top: 1rem;
    }

    /* Step cards in How It Works tab */
    .step-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.85rem;
    }
    .step-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.15rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
    }
    .step-num {
        font-size: 0.72rem;
        font-weight: 800;
        color: #1d4ed8;
        background: #eff6ff;
        display: inline-block;
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
        margin-bottom: 0.5rem;
    }
    .step-title {
        font-size: 0.95rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 0.3rem;
    }
    .step-desc {
        font-size: 0.82rem;
        color: #64748b;
        line-height: 1.45;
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
@st.cache_resource(show_spinner="Initializing neural embedding model...")
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def build_vector_store(pdf_path: str):
    """Loads a PDF, splits into overlapping chunks, and builds a FAISS index."""
    embeddings = get_embeddings()
    loader = PyPDFLoader(pdf_path)
    pages = list(loader.lazy_load())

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
        time.sleep(0.2)

    return vector_store.as_retriever(search_kwargs={"k": 4}), len(pages), len(chunks)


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
            "text": doc.page_content.strip()[:420] + ("..." if len(doc.page_content.strip()) > 420 else ""),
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
if "messages" not in st.session_state:
    st.session_state.messages = []
if "active_source" not in st.session_state:
    st.session_state.active_source = None
if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

sample_available = os.path.exists(SAMPLE_PDF_PATH)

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
        "Upload a PDF document",
        type=["pdf"],
        help="Processed in-memory for your current session.",
    )

    if sample_available:
        use_sample = st.checkbox(
            "Use built-in sample guide",
            value=uploaded_file is None,
        )
    else:
        use_sample = False
        if uploaded_file is None:
            st.caption(f"Sample file `{SAMPLE_PDF_PATH}` not added yet. Upload a PDF above to start.")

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
        st.markdown(f'<span class="badge-green">● Connected · {html.escape(key_source)}</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge-amber">● Missing GOOGLE_API_KEY</span>', unsafe_allow_html=True)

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

# --- Hero Banner with 4 KPI / Capability Pills ---
st.markdown(
    """
    <div class="hero-wrap">
        <div class="hero-eyebrow">DocuPulse AI · Retrieval-Augmented Generation</div>
        <div class="hero-heading">Ask Anything Inside Your PDF.</div>
        <p class="hero-desc">
            Upload reports, research papers, or manuals to get verified, hallucination-free answers backed by exact page numbers and retrieved source passages.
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

# --- Index Active PDF Only When Changed ---
active_source = None
doc_label = None
pdf_path_to_load = None
temp_path = None

if uploaded_file is not None and not use_sample:
    active_source = f"upload:{uploaded_file.name}:{uploaded_file.size}"
    doc_label = uploaded_file.name
elif sample_available and (use_sample or uploaded_file is None):
    active_source = f"sample:{SAMPLE_PDF_PATH}"
    doc_label = os.path.basename(SAMPLE_PDF_PATH)
    pdf_path_to_load = SAMPLE_PDF_PATH

if active_source and active_source != st.session_state.active_source:
    with st.spinner(f"Indexing **{doc_label}** into FAISS vector store..."):
        try:
            if uploaded_file is not None and not use_sample:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.getvalue())
                    temp_path = tmp.name
                pdf_path_to_load = temp_path

            retriever, num_pages, num_chunks = build_vector_store(pdf_path_to_load)
            st.session_state.retriever = retriever
            st.session_state.active_source = active_source
            st.session_state.active_doc_name = doc_label
            st.session_state.num_pages = num_pages
            st.session_state.num_chunks = num_chunks
            st.session_state.messages = []
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)
    st.rerun()

# --- Realistic Product Tabs ---
tab_chat, tab_arch = st.tabs(["💬 Ask Document AI", "⚙️ Pipeline & Architecture"])

with tab_arch:
    st.markdown(
        """
        <div class="step-grid">
            <div class="step-card">
                <div class="step-num">STEP 01</div>
                <div class="step-title">Document Ingestion</div>
                <div class="step-desc">PyPDFLoader extracts raw text page-by-page while preserving exact page metadata for citations.</div>
            </div>
            <div class="step-card">
                <div class="step-num">STEP 02</div>
                <div class="step-title">Smart Chunking</div>
                <div class="step-desc">RecursiveCharacterTextSplitter segments text into 1,000-character chunks with 200-char overlap.</div>
            </div>
            <div class="step-card">
                <div class="step-num">STEP 03</div>
                <div class="step-title">Vector Search</div>
                <div class="step-desc">Hugging Face MiniLM embeddings are indexed inside FAISS to retrieve the top 4 most relevant chunks.</div>
            </div>
            <div class="step-card">
                <div class="step-num">STEP 04</div>
                <div class="step-title">Grounded Answer</div>
                <div class="step-desc">Gemini 3.5 Flash-Lite returns a structured response strictly constrained to the retrieved passages.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with tab_chat:
    if st.session_state.retriever is None:
        st.markdown(
            f"""
            <div class="empty-box">
                <div style="font-size:2.4rem;">📄</div>
                <h3>No document loaded yet</h3>
                <p>
                    Upload any PDF in the left sidebar to index it and start asking questions.<br>
                    To enable a permanent demo document, add <code>{SAMPLE_PDF_PATH}</code> to your GitHub repo.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        # Active Document Status Strip
        st.markdown(
            f"""
            <div class="doc-card">
                <div>
                    <div class="doc-title">📎 {html.escape(st.session_state.active_doc_name)}</div>
                    <div class="doc-sub">{st.session_state.num_pages} pages scanned · {st.session_state.num_chunks} vector chunks indexed in FAISS</div>
                </div>
                <span class="badge-green">● Ready for Q&amp;A</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Quick-try prompt cards when chat is empty
        if not st.session_state.messages:
            st.markdown("**Quick prompts to test this document:**")
            prompts = [
                "Summarize the key takeaways in 5 bullet points",
                "What are the main recommendations or conclusions?",
                "List the important terms and concepts mentioned",
            ]
            cols = st.columns(3)
            for col, text in zip(cols, prompts):
                if col.button(f"✨ {text}", use_container_width=True):
                    st.session_state.pending_question = text
                    st.rerun()

        # Render Chat History
        for msg in st.session_state.messages:
            avatar = "🧑" if msg["role"] == "user" else "📘"
            with st.chat_message(msg["role"], avatar=avatar):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    render_sources(msg.get("sources", []), msg.get("excerpts", []))

        # Chat Input / Trigger
        question = st.chat_input("Ask a specific question about your PDF...")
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
