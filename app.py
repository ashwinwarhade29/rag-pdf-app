import os
import tempfile
import time

import streamlit as st
from pydantic import BaseModel, Field
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- Page Config ---
st.set_page_config(page_title="PDF RAG Assistant", page_icon="📄", layout="centered")
st.title("📄 PDF Q&A Assistant (RAG)")
st.caption("Powered by LangChain, FAISS, Hugging Face Embeddings & Google Gemini")

SAMPLE_PDF_PATH = "data/genai_rag_sample_guide.pdf"
MODEL_NAME = "gemini-3.5-flash-lite"


# --- Structured Output Schema ---
class RAGResponse(BaseModel):
    answer: str = Field(
        description="Clear, concise answer grounded strictly in the provided context."
    )
    found_in_context: bool = Field(
        description="True if the answer was found in the context, False otherwise."
    )


PROMPT = ChatPromptTemplate.from_template(
    """You are a helpful document Q&A assistant.
Answer the user's question using ONLY the context below.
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
        time.sleep(0.5)

    return vector_store.as_retriever(search_kwargs={"k": 4}), len(pages), len(chunks)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def get_api_key(sidebar_key: str) -> str | None:
    if sidebar_key.strip():
        return sidebar_key.strip()
    env_key = os.getenv("GOOGLE_API_KEY")
    if env_key:
        return env_key
    try:
        return st.secrets.get("GOOGLE_API_KEY")
    except Exception:
        return None


def ask_pdf(question: str, retriever, api_key: str):
    docs = retriever.invoke(question)
    if not docs:
        return {
            "answer": "No relevant sections were found in this PDF.",
            "source_pages": [],
            "error": None,
        }

    pages = sorted({doc.metadata.get("page", 0) + 1 for doc in docs if "page" in doc.metadata})

    try:
        llm = ChatGoogleGenerativeAI(model=MODEL_NAME, api_key=api_key)
        structured_llm = llm.with_structured_output(RAGResponse)
        context = format_docs(docs)
        messages = PROMPT.invoke({"context": context, "question": question})
        response = structured_llm.invoke(messages)

        return {
            "answer": response.answer,
            "source_pages": pages if response.found_in_context else [],
            "error": None,
        }
    except Exception as e:
        error_text = str(e)
        if "429" in error_text or "RESOURCE_EXHAUSTED" in error_text:
            return {
                "answer": "Free-tier API quota reached. Please wait a minute or enter your own Gemini API key in the sidebar.",
                "source_pages": [],
                "error": "rate_limit",
            }
        return {
            "answer": f"Something went wrong: {error_text}",
            "source_pages": [],
            "error": "general",
        }


# --- Sidebar Controls ---
with st.sidebar:
    st.header("Settings")
    user_api_key = st.text_input(
        "Gemini API Key (optional)",
        type="password",
        help="Overrides the default server key if you hit free-tier limits.",
    )
    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
    use_sample = st.checkbox(
        "Use sample PDF",
        value=uploaded_file is None,
        disabled=uploaded_file is None,
    )
    if st.button("Clear chat history"):
        st.session_state.messages = []
        st.rerun()

# --- Session State Initialization ---
if "messages" not in st.session_state:
    st.session_state.messages = []

if "active_source" not in st.session_state:
    st.session_state.active_source = None

if "retriever" not in st.session_state:
    st.session_state.retriever = None

# --- Index Active PDF Only When It Changes ---
active_source = None
pdf_path_to_load = None
temp_path = None

if uploaded_file is not None and not use_sample:
    active_source = f"upload:{uploaded_file.name}:{uploaded_file.size}"
elif os.path.exists(SAMPLE_PDF_PATH):
    active_source = f"sample:{SAMPLE_PDF_PATH}"
    pdf_path_to_load = SAMPLE_PDF_PATH

if active_source and active_source != st.session_state.active_source:
    with st.spinner("Indexing PDF into FAISS..."):
        try:
            if uploaded_file is not None and not use_sample:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.getvalue())
                    temp_path = tmp.name
                pdf_path_to_load = temp_path

            retriever, num_pages, num_chunks = build_vector_store(pdf_path_to_load)
            st.session_state.retriever = retriever
            st.session_state.active_source = active_source
            st.session_state.doc_stats = f"{num_pages} pages → {num_chunks} chunks"
            st.session_state.messages = []
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

if st.session_state.retriever is None:
    st.info("Upload a PDF in the sidebar (or place `genai_rag_sample_guide.pdf` in `data/`) to start.")
    st.stop()

st.sidebar.success(f"Ready: {st.session_state.get('doc_stats', '')}")

# --- Chat History Display ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.caption(f"Source pages: {', '.join(map(str, msg['sources']))}")

# --- Chat Input ---
if question := st.chat_input("Ask a question about the PDF..."):
    api_key = get_api_key(user_api_key)
    if not api_key:
        st.error("Missing Gemini API key. Enter one in the sidebar or set GOOGLE_API_KEY.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching document and generating answer..."):
            result = ask_pdf(question, st.session_state.retriever, api_key)
        st.markdown(result["answer"])
        if result["source_pages"]:
            st.caption(f"Source pages: {', '.join(map(str, result['source_pages']))}")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "sources": result["source_pages"],
        }
    )
    