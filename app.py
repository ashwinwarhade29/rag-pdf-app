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
    page_title="DocuMind · PDF RAG Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

SAMPLE_PDF_PATH = "data/genai_rag_sample_guide.pdf"
MODEL_NAME = "gemini-3.5-flash-lite"

# --- Custom CSS for a Modern, Realistic UI ---
st.markdown(
    """
    <style>
    /* Layout spacing */
    .block-container {
        max-width: 980px;
        padding-top: 1.8rem;
        padding-bottom: 3rem;
    }

    /* Hide default Streamlit footer/menu clutter */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }

    /* Hero Banner */
    .hero-card {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.92) 0%, rgba(15, 23, 42, 0.96) 100%);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 18px;
        padding: 1.5rem 1.8rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.18);
    }
    .hero-badge {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #93c5fd;
        background: rgba(59, 130, 246, 0.15);
        border: 1px solid rgba(59, 130, 246, 0.35);
        border-radius: 999px;
        padding: 0.22rem 0.65rem;
        margin-bottom: 0.6rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0 0 0.35rem 0;
        line-height: 1.2;
    }
    .hero-sub {
        color: #94a3b8;
        font-size: 0.95rem;
        margin: 0;
    }

    /* Stack chips */
    .chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 0.95rem;
    }
    .tech-chip {
        font-size: 0.75rem;
        color: #cbd5e1;
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 8px;
        padding: 0.22rem 0.6rem;
    }

    /* Document status strip */
    .doc-strip {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.75rem;
        background: rgba(15, 23, 42, 0.55);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 0.7rem 1rem;
        margin-bottom: 1.1rem;
        font-size: 0.86rem;
        color: #e2e8f0;
    }
    .doc-meta {
        display: flex;
        gap: 0.9rem;
        color: #94a3b8;
        font-size: 0.82rem;
    }
    .status-pill-ok {
        display: inline-block;
        font-size: 0.75rem;
        font-weight: 600;
        color: #4ade80;
        background: rgba(34, 197, 94, 0.12);
        border: 1px solid rgba(34, 197, 94, 0.35);
        border-radius: 999px;
        padding: 0.15rem 0.6rem;
    }
    .status-pill-warn {
        display: inline-block;
        font-size: 0.75rem;
        font-weight: 600;
        color: #fbbf24;
        background: rgba(245, 158, 11, 0.12);
        border: 1px solid rgba(245, 158, 11, 0.35);
        border-radius: 999px;
        padding: 0.15rem 0.6rem;
    }

    /* Empty state card */
    .empty-card {
        border: 1px dashed rgba(148, 163, 184, 0.35);
        border-radius: 16px;
        padding: 2.2rem 1.6rem;
        text-align: center;
        background: rgba(15, 23, 42, 0.3);
        margin-top: 0.75rem;
    }
    .empty-card h3 {
        margin: 0.4rem 0 0.4rem 0;
        color: #f1f5f9;
    }
    .empty-card p {
        color: #94a3b8;
        font-size: 0.92rem;
        margin: 0 auto;
        max-width: 520px;
    }

    /* Source page badges */
    .source-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.4rem;
        margin-top: 0.55rem;
    }
    .source-label {
        font-size: 0.76rem;
        color: #94a3b8;
        margin-right: 0.15rem;
    }
    .page-badge {
        font-size: 0.73rem;
        font-weight: 600;
        color: #93c5fd;
        background: rgba(59, 130, 246, 0.14);
        border: 1px solid rgba(59, 130, 246, 0.32);
        border-radius: 999px;
        padding: 0.12rem 0.55rem;
    }

    /* Sidebar polish */
    section[data-testid="stSidebar"] {
        border-right: 1px solid rgba(148, 163, 184, 0.14);
    }
    .sidebar-brand {
        font-size: 1.15rem;
        font-weight: 700;
        margin-bottom: 0.15rem;
    }
    .sidebar-caption {
        font-size: 0.8rem;
        color: #94a3b8;
        margin-bottom: 1rem;
    }

    /* Full-width sidebar buttons */
    section[data-testid="stSidebar"] .stButton > button {
        width: 100%;
        border-radius: 10px;
    }

    /* Snippet box inside expander */
    .snippet-box {
        background: rgba(15, 23, 42, 0.45);
        border-left: 3px solid #3b82f6;
        border-radius: 6px;
        padding: 0.65rem 0.85rem;
        margin-bottom: 0.55rem;
        font-size: 0.84rem;
        color: #cbd5e1;
        line-height: 1.45;
    }
    .snippet-meta {
        font-size: 0.74rem;
        font-weight: 600;
        color: #93c5fd;
        margin-bottom: 0.25rem;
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
    """You are a helpful, accurate document Q&A assistant.
Answer the user's question using ONLY the context below.
Use clean Markdown (short paragraphs or bullet points) when helpful.
If the answer is not in the context, say "I could not find this information in the provided document." and set found_in_context to False.

Context:
{context}

Question:
{question}
"""
)


# --- Cached Resources ---
@st.cache_resource(show_spinner="Loading embedding model...")
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def build_vector_store(pdf_path: str):
    """Loads any PDF (sample or uploaded), splits it, and returns a FAISS retriever."""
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
    """Returns (api_key, source_label) checking sidebar, env vars, and Streamlit Secrets."""
    if sidebar_key.strip():
        return sidebar_key.strip(), "Sidebar key"

    for name in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
        env_key = os.getenv(name)
        if env_key and env_key.strip():
            return env_key.strip(), f"Env ({name})"

    try:
        for name in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
            secret_key = st.secrets.get(name)
            if secret_key and str(secret_key).strip():
                return str(secret_key).strip(), f"Secrets ({name})"
    except Exception:
        pass

    return None, "Not set"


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
            "text": doc.page_content.strip()[:380] + ("..." if len(doc.page_content.strip()) > 380 else ""),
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
                "answer": "Free-tier API quota reached. Please wait a minute or enter your own Gemini API key in the sidebar.",
                "source_pages": [],
                "excerpts": [],
                "error": "rate_limit",
            }
        return {
            "answer": f"Something went wrong while calling Gemini: `{error_text}`",
            "source_pages": [],
            "excerpts": [],
            "error": "general",
        }


def render_sources(source_pages: list[int], excerpts: list[dict] | None = None):
    if source_pages:
        badges = "".join(f'<span class="page-badge">p. {p}</span>' for p in source_pages)
        st.markdown(
            f'<div class="source-row"><span class="source-label">Sources:</span>{badges}</div>',
            unsafe_allow_html=True,
        )
    if excerpts:
        with st.expander("View retrieved excerpts"):
            for ex in excerpts:
                safe_text = html.escape(ex["text"]).replace("\n", "<br>")
                st.markdown(
                    f'<div class="snippet-box">'
                    f'<div class="snippet-meta">Page {ex["page"]}</div>'
                    f'{safe_text}'
                    f'</div>',
                    unsafe_allow_html=True,
                )


def process_question(question: str, api_key: str):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching document and generating grounded answer..."):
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


# --- Session State Initialization ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "active_source" not in st.session_state:
    st.session_state.active_source = None
if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

sample_available = os.path.exists(SAMPLE_PDF_PATH)

# --- Sidebar Controls ---
with st.sidebar:
    st.markdown('<div class="sidebar-brand">📄 DocuMind RAG</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sidebar-caption">Grounded PDF Q&A · LangChain & Gemini</div>',
        unsafe_allow_html=True,
    )

    st.markdown("#### Document Source")
    uploaded_file = st.file_uploader(
        "Upload a PDF file",
        type=["pdf"],
        help="Your file is indexed in-memory for this session only.",
    )

    if sample_available:
        use_sample = st.checkbox(
            "Use built-in sample PDF",
            value=uploaded_file is None,
            help=f"Loads `{SAMPLE_PDF_PATH}` automatically.",
        )
    else:
        use_sample = False
        if uploaded_file is None:
            st.caption(
                f"Sample PDF not found at `{SAMPLE_PDF_PATH}`. Upload a PDF above or add the file to your repo."
            )

    st.divider()
    st.markdown("#### API Configuration")
    user_api_key = st.text_input(
        "Gemini API Key (optional)",
        type="password",
        placeholder="AIza...",
        help="Overrides the server GOOGLE_API_KEY secret if set.",
    )

    resolved_key, key_source = get_api_key(user_api_key)
    if resolved_key:
        st.markdown(
            f'<span class="status-pill-ok">● Key ready ({html.escape(key_source)})</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="status-pill-warn">● Missing GOOGLE_API_KEY</span>',
            unsafe_allow_html=True,
        )

    st.divider()
    if st.session_state.get("active_doc_name"):
        st.markdown("#### Active Index")
        st.caption(f"**File:** {st.session_state.active_doc_name}")
        c1, c2 = st.columns(2)
        c1.metric("Pages", st.session_state.get("num_pages", 0))
        c2.metric("Chunks", st.session_state.get("num_chunks", 0))

    if st.button("🗑️ Clear chat history", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- Main Hero Header ---
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-badge">Retrieval-Augmented Generation</div>
        <div class="hero-title">PDF Q&amp;A Assistant</div>
        <p class="hero-sub">
            Ask questions about any PDF and get concise, grounded answers with exact page citations and source excerpts.
        </p>
        <div class="chip-row">
            <span class="tech-chip">LangChain</span>
            <span class="tech-chip">FAISS Vector Store</span>
            <span class="tech-chip">MiniLM Embeddings</span>
            <span class="tech-chip">Google Gemini</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Determine & Index Active PDF Only When It Changes ---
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

# --- Empty State When No PDF Is Loaded ---
if st.session_state.retriever is None:
    st.markdown(
        f"""
        <div class="empty-card">
            <div style="font-size:2.2rem;">📂</div>
            <h3>Upload a PDF to get started</h3>
            <p>
                Choose any PDF from the sidebar to index it into FAISS and start asking questions.<br>
                To enable the permanent demo document, add <code>{SAMPLE_PDF_PATH}</code> to your repository.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

# --- Active Document Status Strip ---
st.markdown(
    f"""
    <div class="doc-strip">
        <div><strong>Active document:</strong> {html.escape(st.session_state.active_doc_name)}</div>
        <div class="doc-meta">
            <span>{st.session_state.num_pages} pages</span>
            <span>·</span>
            <span>{st.session_state.num_chunks} chunks indexed</span>
            <span>·</span>
            <span class="status-pill-ok">Ready</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Starter Prompt Chips (shown when chat is empty) ---
if not st.session_state.messages:
    st.caption("Try asking:")
    suggestions = [
        "Summarize the key points of this document",
        "What are the main conclusions or recommendations?",
        "List the important terms or concepts explained",
    ]
    cols = st.columns(len(suggestions))
    for col, prompt_text in zip(cols, suggestions):
        if col.button(prompt_text, use_container_width=True):
            st.session_state.pending_question = prompt_text
            st.rerun()

# --- Chat History Display ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_sources(msg.get("sources", []), msg.get("excerpts", []))

# --- Handle Pending Chip Click or Chat Input ---
question = st.chat_input("Ask a question about the PDF...")
if st.session_state.pending_question and not question:
    question = st.session_state.pending_question
    st.session_state.pending_question = None

if question:
    api_key, _ = get_api_key(user_api_key)
    if not api_key:
        st.error(
            "Missing Gemini API key. Add `GOOGLE_API_KEY = \"your_key\"` under "
            "Streamlit Cloud → Settings → Secrets, or paste one in the sidebar."
        )
        st.stop()

    process_question(question, api_key)
