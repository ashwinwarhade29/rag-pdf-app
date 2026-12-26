import html
import os
import re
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


def clean_display_name(filename: str) -> str:
    """Normalize accidental duplicate .pdf suffixes or trailing dots (e.g. .pdf.pdf -> .pdf)."""
    name = filename.strip().rstrip(".")
    if re.search(r"(\.pdf)+$", name, flags=re.IGNORECASE):
        return re.sub(r"(\.pdf)+$", ".pdf", name, flags=re.IGNORECASE)
    return name


def clean_excerpt_text(text: str, max_chars: int = 480) -> str:
    """Collapse jagged PDF single line breaks inside paragraphs while preserving paragraph breaks."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    paragraphs = re.split(r"\n\s*\n", normalized)
    cleaned_paragraphs = []
    for para in paragraphs:
        collapsed = re.sub(r"\s*\n\s*", " ", para)
        collapsed = re.sub(r"[ \t]{2,}", " ", collapsed).strip()
        if collapsed:
            cleaned_paragraphs.append(collapsed)

    result = "\n\n".join(cleaned_paragraphs)
    if len(result) > max_chars:
        result = result[:max_chars].rsplit(" ", 1)[0].rstrip(",;:") + "..."
    return result


def find_sample_pdf() -> Path | None:
    """Find the preferred sample PDF inside data/, or fall back to the first PDF present."""
    if not DATA_DIR.exists():
        return None
    preferred = DATA_DIR / PREFERRED_PDF_NAME
    if preferred.is_file():
        return preferred
    pdfs = sorted(
        p for p in DATA_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"
    )
    return pdfs[0] if pdfs else None


# --- Scoped Design System (Slate + Royal Blue, Desktop + Mobile) ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --dp-navy: #0f172a;
        --dp-navy-light: #1e293b;
        --dp-slate-700: #334155;
        --dp-slate-600: #475569;
        --dp-slate-500: #64748b;
        --dp-border: #e2e8f0;
        --dp-border-strong: #cbd5e1;
        --dp-canvas: #f8fafc;
        --dp-surface: #ffffff;
        --dp-primary: #2563eb;
        --dp-primary-dark: #1d4ed8;
        --dp-primary-soft: #eff6ff;
        --dp-primary-border: #bfdbfe;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background: var(--dp-canvas) !important;
        color: var(--dp-navy) !important;
        overflow-x: hidden;
    }

    /* Dark slate top bar so Streamlit toolbar icons stay crisp */
    header[data-testid="stHeader"] {
        background: var(--dp-navy) !important;
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        height: 3rem;
    }
    header[data-testid="stHeader"] button,
    header[data-testid="stHeader"] a,
    header[data-testid="stHeader"] span,
    header[data-testid="stHeader"] svg {
        color: #f8fafc !important;
        fill: #f8fafc !important;
    }
    footer { visibility: hidden; }

    /* Main content column */
    .block-container {
        max-width: 1060px;
        padding: 3.9rem 1.5rem 6.2rem 1.5rem;
        box-sizing: border-box;
    }

    section[data-testid="stMain"] p,
    section[data-testid="stMain"] li,
    section[data-testid="stMain"] h1,
    section[data-testid="stMain"] h2,
    section[data-testid="stMain"] h3,
    section[data-testid="stMain"] h4,
    section[data-testid="stMain"] label {
        color: var(--dp-navy) !important;
    }

    /* --- Sidebar: Dark Navy, High Contrast, Anchored Footer --- */
    section[data-testid="stSidebar"] {
        background: var(--dp-navy) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.08);
        min-width: 280px !important;
        max-width: 296px !important;
    }
    section[data-testid="stSidebar"] > div:first-child {
        padding: 0.9rem 1rem 0.65rem 1rem !important;
    }
    @media (min-width: 901px) {
        section[data-testid="stSidebar"],
        section[data-testid="stSidebar"] > div:first-child,
        section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
            height: 100vh !important;
            overflow-y: hidden !important;
        }
        section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
            display: flex;
            flex-direction: column;
            min-height: calc(100vh - 3.6rem);
        }
    }
    section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        gap: 0.45rem !important;
    }
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] .stCaption {
        color: #f1f5f9 !important;
        font-size: 0.8rem !important;
        margin-bottom: 0.1rem !important;
    }
    section[data-testid="stSidebar"] svg {
        color: #e2e8f0 !important;
        fill: #e2e8f0 !important;
    }
    section[data-testid="stSidebar"] hr {
        margin: 0.35rem 0 !important;
        border-color: rgba(255, 255, 255, 0.12) !important;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
        background: rgba(255, 255, 255, 0.06) !important;
        border: 1px dashed rgba(148, 163, 184, 0.48) !important;
        border-radius: 10px !important;
        padding: 0.45rem 0.6rem !important;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {
        color: #f1f5f9 !important;
        font-size: 0.76rem !important;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
        background: var(--dp-primary) !important;
        border: none !important;
        color: #ffffff !important;
        padding: 0.2rem 0.65rem !important;
        border-radius: 7px !important;
    }
    section[data-testid="stSidebar"] [data-testid="stTextInput"] input {
        background: rgba(255, 255, 255, 0.08) !important;
        color: #f8fafc !important;
        border: 1px solid rgba(148, 163, 184, 0.35) !important;
        border-radius: 8px !important;
        padding: 0.35rem 0.6rem !important;
        font-size: 0.8rem !important;
    }
    section[data-testid="stSidebar"] [data-testid="stTextInput"] input::placeholder {
        color: #94a3b8 !important;
    }
    section[data-testid="stSidebar"] .stButton > button {
        background: rgba(255, 255, 255, 0.09) !important;
        color: #f8fafc !important;
        border: 1px solid rgba(255, 255, 255, 0.22) !important;
        border-radius: 8px !important;
        font-size: 0.8rem !important;
        font-weight: 600 !important;
        padding: 0.38rem 0.65rem !important;
    }
    section[data-testid="stSidebar"] .stButton > button:hover {
        background: var(--dp-primary) !important;
        border-color: var(--dp-primary) !important;
    }

    .dp-sb-brand {
        font-size: 1.15rem;
        font-weight: 800;
        color: #ffffff;
        line-height: 1.2;
    }
    .dp-sb-sub {
        font-size: 0.72rem;
        color: #93c5fd;
        margin-bottom: 0.25rem;
    }
    .dp-sb-specs {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 10px;
        padding: 0.5rem 0.7rem;
        font-size: 0.73rem;
        color: #e2e8f0;
        line-height: 1.5;
    }
    .dp-sb-label {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #93c5fd;
        margin-top: 0.15rem;
    }
    .dp-sb-footer {
        font-size: 0.72rem;
        color: #cbd5e1;
        text-align: center;
        padding-top: 0.5rem;
        border-top: 1px solid rgba(255, 255, 255, 0.12);
        margin-top: 0.3rem;
    }

    /* --- Top Navbar Card --- */
    .dp-topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.75rem;
        background: var(--dp-surface);
        border: 1px solid var(--dp-border);
        border-radius: 12px;
        padding: 0.65rem 1.15rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
    }
    .dp-brand-left {
        display: flex;
        align-items: center;
        gap: 0.55rem;
        min-width: 0;
    }
    .dp-brand-logo {
        width: 30px;
        height: 30px;
        flex-shrink: 0;
        border-radius: 8px;
        background: linear-gradient(135deg, var(--dp-primary) 0%, #4f46e5 100%);
        color: #ffffff;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.92rem;
        font-weight: 800;
    }
    .dp-brand-name {
        font-size: 1.02rem;
        font-weight: 800;
        color: var(--dp-navy);
        letter-spacing: -0.02em;
        white-space: nowrap;
    }
    .dp-brand-tag {
        font-size: 0.68rem;
        font-weight: 700;
        color: var(--dp-primary-dark);
        background: var(--dp-primary-soft);
        border: 1px solid var(--dp-primary-border);
        padding: 0.1rem 0.5rem;
        border-radius: 999px;
        white-space: nowrap;
    }
    .dp-nav-links {
        display: flex;
        gap: 1.1rem;
        font-size: 0.82rem;
        font-weight: 600;
        color: var(--dp-slate-500);
        white-space: nowrap;
    }
    .dp-nav-active {
        color: var(--dp-primary);
        border-bottom: 2px solid var(--dp-primary);
        padding-bottom: 0.12rem;
    }

    /* --- Hero Banner --- */
    .dp-hero {
        background: linear-gradient(135deg, var(--dp-navy) 0%, var(--dp-navy-light) 48%, var(--dp-primary-dark) 100%);
        border-radius: 16px;
        padding: 1.4rem 1.65rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 10px 24px rgba(15, 23, 42, 0.14);
    }
    .dp-hero-eyebrow {
        display: inline-block;
        font-size: 0.68rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #bfdbfe !important;
        background: rgba(255, 255, 255, 0.1);
        border: 1px solid rgba(191, 219, 254, 0.3);
        border-radius: 999px;
        padding: 0.18rem 0.65rem;
        margin-bottom: 0.45rem;
    }
    .dp-hero-title {
        font-size: 1.65rem;
        font-weight: 800;
        line-height: 1.18;
        margin: 0 0 0.32rem 0;
        letter-spacing: -0.02em;
        color: #ffffff !important;
    }
    section[data-testid="stMain"] .dp-hero p.dp-hero-desc {
        font-size: 0.89rem;
        color: #dbeafe !important;
        max-width: 720px;
        line-height: 1.5;
        margin: 0 0 0.95rem 0;
    }
    .dp-kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.6rem;
    }
    .dp-kpi-card {
        background: rgba(255, 255, 255, 0.09);
        border: 1px solid rgba(255, 255, 255, 0.18);
        border-radius: 10px;
        padding: 0.55rem 0.78rem;
        box-sizing: border-box;
    }
    .dp-kpi-label {
        font-size: 0.67rem;
        color: #bfdbfe !important;
        font-weight: 500;
        margin-bottom: 0.12rem;
    }
    .dp-kpi-val {
        font-size: 0.82rem;
        font-weight: 700;
        color: #ffffff !important;
        line-height: 1.3;
    }

    /* --- Tabs --- */
    div[data-baseweb="tab-list"] {
        border-bottom: 1px solid var(--dp-border) !important;
        gap: 0.5rem;
    }
    button[data-baseweb="tab"],
    button[data-baseweb="tab"] p {
        color: var(--dp-slate-600) !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        opacity: 1 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"],
    button[data-baseweb="tab"][aria-selected="true"] p {
        color: var(--dp-primary) !important;
        font-weight: 700 !important;
    }
    div[data-baseweb="tab-highlight"] {
        background-color: var(--dp-primary) !important;
    }

    /* --- Document Status Card --- */
    .dp-doc-card {
        background: var(--dp-surface);
        border: 1px solid var(--dp-border);
        border-left: 4px solid var(--dp-primary);
        border-radius: 12px;
        padding: 0.95rem 1.15rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
        box-sizing: border-box;
        width: 100%;
    }
    .dp-doc-header {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        margin-bottom: 0.3rem;
    }
    .dp-doc-title {
        font-size: 0.96rem;
        font-weight: 700;
        color: var(--dp-navy);
        word-break: break-word;
    }
    .dp-doc-sub {
        font-size: 0.78rem;
        color: var(--dp-slate-500);
        margin-bottom: 0.45rem;
    }
    .dp-doc-preview {
        font-size: 0.82rem;
        color: var(--dp-slate-700);
        background: var(--dp-canvas);
        border: 1px solid var(--dp-border);
        border-radius: 8px;
        padding: 0.6rem 0.8rem;
        line-height: 1.5;
        word-break: break-word;
    }
    .dp-doc-hint {
        font-size: 0.77rem;
        color: var(--dp-slate-600);
        margin-top: 0.48rem;
    }

    .dp-badge-ok {
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        font-size: 0.71rem;
        font-weight: 700;
        color: #166534;
        background: #dcfce7;
        border: 1px solid #86efac;
        border-radius: 999px;
        padding: 0.18rem 0.65rem;
        white-space: nowrap;
    }
    .dp-badge-warn {
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        font-size: 0.71rem;
        font-weight: 700;
        color: #92400e;
        background: #fef3c7;
        border: 1px solid #fcd34d;
        border-radius: 999px;
        padding: 0.18rem 0.65rem;
        white-space: nowrap;
    }

    /* --- Quick Prompt Buttons --- */
    div[data-testid="stHorizontalBlock"] .stButton > button {
        background: var(--dp-surface) !important;
        color: var(--dp-navy) !important;
        border: 1px solid var(--dp-border-strong) !important;
        border-radius: 10px !important;
        font-size: 0.81rem !important;
        font-weight: 600 !important;
        padding: 0.5rem 0.75rem !important;
        text-align: left !important;
        min-height: 2.65rem;
    }
    div[data-testid="stHorizontalBlock"] .stButton > button:hover {
        border-color: var(--dp-primary) !important;
        color: var(--dp-primary) !important;
        background: var(--dp-primary-soft) !important;
    }

    /* --- Chat Message Bubbles (Consistent Full-Width Alignment) --- */
    [data-testid="stChatMessage"] {
        background: var(--dp-surface) !important;
        border: 1px solid var(--dp-border) !important;
        border-radius: 14px !important;
        padding: 1rem 1.15rem !important;
        margin-bottom: 0.75rem !important;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04) !important;
        box-sizing: border-box !important;
        width: 100% !important;
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background: var(--dp-primary-soft) !important;
        border-color: var(--dp-primary-border) !important;
    }
    [data-testid="stChatMessageContent"] {
        width: 100% !important;
        min-width: 0 !important;
        box-sizing: border-box !important;
    }
    [data-testid="stChatMessageContent"] > div {
        width: 100% !important;
        box-sizing: border-box !important;
    }
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li,
    [data-testid="stChatMessage"] span,
    [data-testid="stChatMessage"] strong,
    [data-testid="stChatMessage"] em,
    [data-testid="stChatMessage"] td,
    [data-testid="stChatMessage"] th {
        color: var(--dp-navy) !important;
        text-align: left;
    }
    [data-testid="stChatMessage"] code {
        color: #1e3a8a !important;
        background: #e0e7ff !important;
        padding: 0.1rem 0.35rem;
        border-radius: 4px;
    }

    /* --- Citations Row (Aligned with Answer & Expander) --- */
    .dp-source-bar {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.4rem;
        width: 100%;
        margin: 0.7rem 0 0.65rem 0;
        padding: 0;
        box-sizing: border-box;
    }
    .dp-source-label {
        font-size: 0.76rem;
        font-weight: 600;
        color: var(--dp-slate-600) !important;
        margin-right: 0.1rem;
    }
    .dp-page-pill {
        display: inline-flex;
        align-items: center;
        font-size: 0.72rem;
        font-weight: 700;
        color: var(--dp-primary-dark) !important;
        background: var(--dp-primary-soft);
        border: 1px solid var(--dp-primary-border);
        border-radius: 999px;
        padding: 0.15rem 0.62rem;
        white-space: nowrap;
    }
    .dp-source-file-tag {
        font-size: 0.72rem;
        color: var(--dp-slate-500) !important;
        margin-left: auto;
        word-break: break-word;
    }

    /* --- Expander & Retrieved Source Excerpt Cards --- */
    [data-testid="stExpander"],
    [data-testid="stExpander"] details {
        width: 100% !important;
        box-sizing: border-box !important;
        background: var(--dp-surface) !important;
        border: 1px solid var(--dp-border-strong) !important;
        border-radius: 10px !important;
        overflow: visible !important;
        margin: 0 !important;
    }
    [data-testid="stExpander"] details > summary,
    [data-testid="stExpander"] summary {
        background: #f1f5f9 !important;
        color: var(--dp-navy) !important;
        padding: 0.62rem 0.9rem !important;
        font-weight: 600 !important;
        font-size: 0.83rem !important;
        border-radius: 9px !important;
    }
    [data-testid="stExpander"] details[open] > summary {
        border-bottom: 1px solid var(--dp-border) !important;
        border-radius: 9px 9px 0 0 !important;
    }
    [data-testid="stExpander"] summary:hover {
        background: #e2e8f0 !important;
    }
    [data-testid="stExpander"] summary span,
    [data-testid="stExpander"] summary p {
        color: var(--dp-navy) !important;
    }
    [data-testid="stExpander"] summary svg {
        fill: var(--dp-primary) !important;
        color: var(--dp-primary) !important;
    }
    [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
        background: var(--dp-surface) !important;
        padding: 12px !important;
        box-sizing: border-box !important;
        width: 100% !important;
        border-radius: 0 0 9px 9px !important;
    }

    .dp-excerpt-list {
        display: flex;
        flex-direction: column;
        gap: 12px;
        width: 100%;
        box-sizing: border-box;
    }
    .dp-excerpt-card {
        width: 100%;
        box-sizing: border-box;
        background: #f8fafc;
        border: 1px solid var(--dp-border);
        border-left: 4px solid var(--dp-primary);
        border-radius: 10px;
        padding: 14px 16px;
        text-align: left;
        overflow-wrap: anywhere;
        word-break: break-word;
    }
    .dp-excerpt-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin-bottom: 8px;
    }
    .dp-excerpt-badge {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 700;
        color: var(--dp-primary-dark) !important;
        background: var(--dp-primary-soft);
        border: 1px solid var(--dp-primary-border);
        border-radius: 6px;
        padding: 0.16rem 0.52rem;
        letter-spacing: 0.01em;
    }
    .dp-excerpt-file {
        font-size: 0.71rem;
        color: var(--dp-slate-500) !important;
    }
    .dp-excerpt-body p.dp-excerpt-text {
        margin: 0 0 8px 0 !important;
        font-size: 0.84rem !important;
        line-height: 1.55 !important;
        color: var(--dp-slate-700) !important;
        text-align: left !important;
        white-space: normal !important;
        word-break: break-word !important;
    }
    .dp-excerpt-body p.dp-excerpt-text:last-child {
        margin-bottom: 0 !important;
    }

    /* --- Bottom Chat Input Bar (Aligned with Main Column) --- */
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div {
        background: var(--dp-canvas) !important;
        border-top: 1px solid var(--dp-border) !important;
        padding: 0.65rem 0 0.75rem 0 !important;
    }
    [data-testid="stBottomBlockContainer"] {
        max-width: 1060px !important;
        padding-left: 1.5rem !important;
        padding-right: 1.5rem !important;
        background: transparent !important;
        box-sizing: border-box !important;
    }
    [data-testid="stChatInput"],
    [data-testid="stChatInput"] > div {
        background: var(--dp-surface) !important;
        border-color: var(--dp-border-strong) !important;
        box-shadow: none !important;
    }
    [data-testid="stChatInput"] {
        border: 1.5px solid var(--dp-border-strong) !important;
        border-radius: 14px !important;
        box-shadow: 0 3px 12px rgba(15, 23, 42, 0.06) !important;
        width: 100% !important;
        box-sizing: border-box !important;
    }
    [data-testid="stChatInput"]:focus-within {
        border-color: var(--dp-primary) !important;
        box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.14) !important;
    }
    [data-testid="stChatInput"] textarea {
        color: var(--dp-navy) !important;
        caret-color: var(--dp-primary) !important;
        background: var(--dp-surface) !important;
        font-size: 0.92rem !important;
    }
    [data-testid="stChatInput"] textarea::placeholder {
        color: var(--dp-slate-500) !important;
        -webkit-text-fill-color: var(--dp-slate-500) !important;
    }
    [data-testid="stChatInput"] button {
        background: var(--dp-primary) !important;
        color: #ffffff !important;
        border-radius: 10px !important;
    }
    [data-testid="stChatInput"] button:hover {
        background: var(--dp-primary-dark) !important;
    }
    [data-testid="stChatInput"] button svg {
        fill: #ffffff !important;
        color: #ffffff !important;
    }

    /* --- Empty State --- */
    .dp-empty-box {
        background: var(--dp-surface);
        border: 2px dashed var(--dp-border-strong);
        border-radius: 14px;
        padding: 2rem 1.25rem;
        text-align: center;
    }

    /* --- Pipeline & Architecture Cards --- */
    .dp-step-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.7rem;
    }
    .dp-step-card {
        background: var(--dp-surface);
        border: 1px solid var(--dp-border);
        border-radius: 12px;
        padding: 1rem;
        box-sizing: border-box;
    }
    .dp-step-num {
        font-size: 0.68rem;
        font-weight: 800;
        color: var(--dp-primary-dark);
        background: var(--dp-primary-soft);
        display: inline-block;
        padding: 0.14rem 0.5rem;
        border-radius: 999px;
        margin-bottom: 0.4rem;
    }
    .dp-step-title {
        font-size: 0.9rem;
        font-weight: 700;
        color: var(--dp-navy);
        margin-bottom: 0.25rem;
    }
    .dp-step-desc {
        font-size: 0.8rem;
        color: var(--dp-slate-600);
        line-height: 1.5;
    }

    /* --- Tablet & Mobile Responsive Rules --- */
    @media (max-width: 768px) {
        .block-container {
            padding: 3.6rem 0.85rem 5.9rem 0.85rem;
        }
        [data-testid="stBottomBlockContainer"] {
            padding-left: 0.85rem !important;
            padding-right: 0.85rem !important;
        }
        section[data-testid="stSidebar"] {
            min-width: 260px !important;
            max-width: 85vw !important;
        }
        .dp-nav-links {
            display: none;
        }
        .dp-topbar {
            padding: 0.58rem 0.85rem;
        }
        .dp-hero {
            padding: 1.1rem 1rem;
            border-radius: 14px;
        }
        .dp-hero-title {
            font-size: 1.35rem;
        }
        section[data-testid="stMain"] .dp-hero p.dp-hero-desc {
            font-size: 0.83rem;
            margin-bottom: 0.78rem;
        }
        .dp-kpi-grid,
        .dp-step-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.5rem;
        }
        .dp-kpi-card {
            padding: 0.45rem 0.65rem;
        }
        .dp-kpi-val {
            font-size: 0.76rem;
        }
        .dp-doc-card {
            padding: 0.82rem 0.9rem;
        }
        .dp-doc-header {
            flex-direction: column;
            align-items: flex-start;
        }
        .dp-source-file-tag {
            margin-left: 0;
            width: 100%;
        }
        [data-testid="stChatMessage"] {
            padding: 0.8rem 0.85rem !important;
        }
        .dp-excerpt-card {
            padding: 12px 13px;
        }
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
    """Load a PDF, build a FAISS index, and return retriever, page/chunk counts, and preview."""
    embeddings = get_embeddings()
    loader = PyPDFLoader(pdf_path)
    pages = list(loader.lazy_load())

    first_text = " ".join(p.page_content.strip() for p in pages[:2] if p.page_content).strip()
    preview = clean_excerpt_text(first_text, max_chars=260)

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
    """Check sidebar input, environment variables, and Streamlit Cloud Secrets."""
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


def ask_pdf(question: str, retriever, api_key: str, active_doc_name: str):
    docs = retriever.invoke(question)
    if not docs:
        return {
            "answer": "No relevant sections were found in this PDF.",
            "source_pages": [],
            "excerpts": [],
            "source_file": active_doc_name,
            "error": None,
        }

    pages = sorted({doc.metadata.get("page", 0) + 1 for doc in docs if "page" in doc.metadata})
    excerpts = [
        {
            "page": doc.metadata.get("page", 0) + 1,
            "file": clean_display_name(
                os.path.basename(doc.metadata.get("source", active_doc_name))
            ),
            "text": clean_excerpt_text(doc.page_content, max_chars=480),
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
            "source_file": active_doc_name,
            "error": None,
        }
    except Exception as e:
        error_text = str(e)
        if "429" in error_text or "RESOURCE_EXHAUSTED" in error_text:
            return {
                "answer": "Free-tier API quota reached. Please wait a minute or paste your own Gemini API key in the sidebar.",
                "source_pages": [],
                "excerpts": [],
                "source_file": active_doc_name,
                "error": "rate_limit",
            }
        return {
            "answer": f"Unable to generate response: `{error_text}`",
            "source_pages": [],
            "excerpts": [],
            "source_file": active_doc_name,
            "error": "general",
        }


def render_sources(
    source_pages: list[int],
    excerpts: list[dict] | None = None,
    source_file: str | None = None,
):
    display_file = clean_display_name(source_file) if source_file else ""
    if source_pages:
        pills = "".join(f'<span class="dp-page-pill">Page {p}</span>' for p in source_pages)
        file_tag = (
            f'<span class="dp-source-file-tag">{html.escape(display_file)}</span>'
            if display_file
            else ""
        )
        st.markdown(
            f'<div class="dp-source-bar">'
            f'<span class="dp-source-label">Cited from:</span>'
            f'{pills}'
            f'{file_tag}'
            f'</div>',
            unsafe_allow_html=True,
        )

    if excerpts:
        with st.expander("View retrieved source excerpts"):
            cards_html = []
            for ex in excerpts:
                ex_file = clean_display_name(ex.get("file") or display_file)
                paragraphs = [p for p in ex["text"].split("\n\n") if p.strip()]
                body_html = "".join(
                    f'<p class="dp-excerpt-text">{html.escape(p)}</p>' for p in paragraphs
                )
                file_html = (
                    f'<span class="dp-excerpt-file">{html.escape(ex_file)}</span>'
                    if ex_file
                    else ""
                )
                cards_html.append(
                    f'<div class="dp-excerpt-card">'
                    f'<div class="dp-excerpt-header">'
                    f'<span class="dp-excerpt-badge">Page {ex["page"]}</span>'
                    f'{file_html}'
                    f'</div>'
                    f'<div class="dp-excerpt-body">{body_html}</div>'
                    f'</div>'
                )
            st.markdown(
                f'<div class="dp-excerpt-list">{"".join(cards_html)}</div>',
                unsafe_allow_html=True,
            )


# --- Session State ---
for key, default in [
    ("messages", []),
    ("active_source", None),
    ("active_doc_name", ""),
    ("retriever", None),
    ("pending_question", None),
    ("doc_preview", ""),
    ("is_sample", False),
]:
    if key not in st.session_state:
        st.session_state[key] = default

sample_pdf_path = find_sample_pdf()
sample_available = sample_pdf_path is not None
sample_display_name = clean_display_name(sample_pdf_path.name) if sample_pdf_path else ""

# --- Dark-Navy Sidebar ---
with st.sidebar:
    st.markdown('<div class="dp-sb-brand">📘 DocuPulse AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="dp-sb-sub">Enterprise Document Intelligence</div>', unsafe_allow_html=True)

    st.markdown(
        """
        <div class="dp-sb-specs">
            <strong>Engine:</strong> LangChain + FAISS<br>
            <strong>Embeddings:</strong> all-MiniLM-L6-v2<br>
            <strong>LLM:</strong> Gemini 3.5 Flash-Lite<br>
            <strong>Mode:</strong> Strict Page Citations
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown('<div class="dp-sb-label">Document Source</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload your own PDF (optional)",
        type=["pdf"],
        help="Switch away from the pre-loaded guide.",
    )

    if sample_available:
        use_sample = st.checkbox(
            f"Use built-in PDF ({sample_display_name})",
            value=uploaded_file is None,
            disabled=uploaded_file is None,
        )
    else:
        use_sample = False
        st.caption("No PDF found in `data/`. Upload one above.")

    st.divider()
    st.markdown('<div class="dp-sb-label">API Key</div>', unsafe_allow_html=True)
    user_api_key = st.text_input(
        "Gemini API Key (optional)",
        type="password",
        placeholder="Paste AIza... key",
        help="Overrides the server GOOGLE_API_KEY secret.",
    )
    resolved_key, key_source = get_api_key(user_api_key)
    if resolved_key:
        st.markdown(
            f'<span class="dp-badge-ok">● Connected · {html.escape(key_source)}</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="dp-badge-warn">● Missing GOOGLE_API_KEY</span>',
            unsafe_allow_html=True,
        )

    st.divider()
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown(
        '<div class="dp-sb-footer">Built by <strong>Ashwin Warhade</strong></div>',
        unsafe_allow_html=True,
    )

# --- Top Navbar Card ---
st.markdown(
    """
    <div class="dp-topbar">
        <div class="dp-brand-left">
            <div class="dp-brand-logo">D</div>
            <div class="dp-brand-name">DocuPulse AI</div>
            <span class="dp-brand-tag">RAG v2.0</span>
        </div>
        <div class="dp-nav-links">
            <span>Workspace</span>
            <span>Documents</span>
            <span>Citations</span>
            <span class="dp-nav-active">Document AI</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Hero Banner ---
st.markdown(
    """
    <div class="dp-hero">
        <div class="dp-hero-eyebrow">DocuPulse AI · Retrieval-Augmented Generation</div>
        <div class="dp-hero-title">Ask Anything Inside Your PDF.</div>
        <p class="dp-hero-desc">
            Start chatting immediately with the pre-loaded guide below—or upload your own PDF in the sidebar for grounded answers with exact page citations.
        </p>
        <div class="dp-kpi-grid">
            <div class="dp-kpi-card">
                <div class="dp-kpi-label">Vector Retrieval</div>
                <div class="dp-kpi-val">⚡ FAISS Top-K (k=4)</div>
            </div>
            <div class="dp-kpi-card">
                <div class="dp-kpi-label">Semantic Embeddings</div>
                <div class="dp-kpi-val">🧠 all-MiniLM-L6-v2</div>
            </div>
            <div class="dp-kpi-card">
                <div class="dp-kpi-label">Answer Generation</div>
                <div class="dp-kpi-val">✨ Gemini 3.5 Flash-Lite</div>
            </div>
            <div class="dp-kpi-card">
                <div class="dp-kpi-label">Verification Mode</div>
                <div class="dp-kpi-val">🔒 Strictly Grounded</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Determine & Index Active PDF ---
active_source = None
doc_label = None
pdf_path_to_load = None
is_sample_doc = False

if uploaded_file is not None and not use_sample:
    active_source = f"upload:{uploaded_file.name}:{uploaded_file.size}"
    doc_label = clean_display_name(uploaded_file.name)
    is_sample_doc = False
elif sample_available:
    active_source = f"sample:{sample_pdf_path}"
    doc_label = sample_display_name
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

# --- Tabs ---
tab_chat, tab_arch = st.tabs(["💬 Ask Document AI", "⚙️ Pipeline & Architecture"])

with tab_arch:
    st.markdown(
        """
        <div class="dp-step-grid">
            <div class="dp-step-card">
                <div class="dp-step-num">STEP 01</div>
                <div class="dp-step-title">Document Ingestion</div>
                <div class="dp-step-desc">PyPDFLoader extracts text page-by-page while keeping exact page numbers for citations.</div>
            </div>
            <div class="dp-step-card">
                <div class="dp-step-num">STEP 02</div>
                <div class="dp-step-title">Smart Chunking</div>
                <div class="dp-step-desc">RecursiveCharacterTextSplitter creates 1,000-char chunks with 200-char overlap.</div>
            </div>
            <div class="dp-step-card">
                <div class="dp-step-num">STEP 03</div>
                <div class="dp-step-title">Vector Search</div>
                <div class="dp-step-desc">all-MiniLM-L6-v2 embeddings indexed in FAISS retrieve the top 4 most relevant passages.</div>
            </div>
            <div class="dp-step-card">
                <div class="dp-step-num">STEP 04</div>
                <div class="dp-step-title">Grounded Answer</div>
                <div class="dp-step-desc">Gemini 3.5 Flash-Lite answers strictly from the retrieved passages with source links.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with tab_chat:
    if st.session_state.retriever is None:
        st.markdown(
            """
            <div class="dp-empty-box">
                <div style="font-size:2.2rem;">📄</div>
                <h3>No document loaded yet</h3>
                <p>Upload any PDF from the sidebar to index it and start chatting.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        clean_active_name = clean_display_name(st.session_state.active_doc_name)
        source_tag = (
            "Pre-loaded demo file" if st.session_state.is_sample else "Uploaded file"
        )
        preview_html = (
            f'<div class="dp-doc-preview"><strong>Inside this file:</strong> {html.escape(st.session_state.doc_preview)}</div>'
            if st.session_state.doc_preview
            else ""
        )
        switch_hint = (
            "You can continue asking questions about this pre-loaded PDF below, or upload a new PDF in the sidebar anytime."
            if st.session_state.is_sample
            else "You are chatting with your uploaded PDF. Clear it in the sidebar to switch back to the built-in guide."
        )

        st.markdown(
            f"""
            <div class="dp-doc-card">
                <div class="dp-doc-header">
                    <div class="dp-doc-title">📎 {html.escape(clean_active_name)}</div>
                    <span class="dp-badge-ok">● Ready • {source_tag}</span>
                </div>
                <div class="dp-doc-sub">{st.session_state.num_pages} pages scanned • {st.session_state.num_chunks} chunks indexed in FAISS</div>
                {preview_html}
                <div class="dp-doc-hint">💡 {switch_hint}</div>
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
                    render_sources(
                        msg.get("sources", []),
                        msg.get("excerpts", []),
                        msg.get("source_file", clean_active_name),
                    )

# --- Always-Visible Bottom Chat Input ---
if st.session_state.retriever is not None:
    clean_active_name = clean_display_name(st.session_state.active_doc_name)
    question = st.chat_input(f"Ask a question about {clean_active_name}...")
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
                    result = ask_pdf(
                        question,
                        st.session_state.retriever,
                        api_key,
                        clean_active_name,
                    )
                st.markdown(result["answer"])
                render_sources(
                    result["source_pages"],
                    result["excerpts"],
                    result["source_file"],
                )

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result["answer"],
                "sources": result["source_pages"],
                "excerpts": result["excerpts"],
                "source_file": result["source_file"],
            }
        )
