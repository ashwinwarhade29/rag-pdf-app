from datetime import datetime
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

# =============================================================================
# 1. PAGE CONFIG & CONSTANTS
# =============================================================================
st.set_page_config(
    page_title="DocuPulse AI | Document Intelligence",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_TITLE = "DocuPulse AI"
APP_SUBTITLE = "Document Intelligence"
APP_VERSION = "RAG v2.0"
AUTHOR_NAME = "Ashwin Warhade"

MODEL_NAME = "gemini-3.5-flash-lite"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
BATCH_SIZE = 50
RETRIEVER_K = 4

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PREFERRED_PDF_NAME = "genai_rag_sample_guide.pdf"

QUICK_PROMPTS = [
    "What is this document about? Summarize it in 5 bullets",
    "List the key concepts, terms, or steps covered",
    "What are the main conclusions or recommendations?",
]

FOLLOW_UP_PROMPTS = [
    "Explain that in simpler terms",
    "Give a concrete example from the document",
    "What are the key takeaways to remember?",
]

GREETING_WORDS = {
    "hi", "hii", "hiii", "hey", "heyy", "hello", "hola", "namaste",
    "good morning", "good afternoon", "good evening", "yo", "sup",
}

ARCHITECTURE_STEPS = [
    (
        "STEP 01",
        "Document Ingestion",
        "PyPDFLoader extracts text page-by-page while keeping exact page numbers for citations.",
    ),
    (
        "STEP 02",
        "Smart Chunking",
        "RecursiveCharacterTextSplitter creates 1,000-char chunks with 200-char overlap.",
    ),
    (
        "STEP 03",
        "Vector Search",
        "all-MiniLM-L6-v2 embeddings indexed in FAISS retrieve the top 4 most relevant passages.",
    ),
    (
        "STEP 04",
        "Grounded Answer",
        "Gemini 3.5 Flash-Lite answers strictly from the retrieved passages with source links.",
    ),
]


# =============================================================================
# 2. DESIGN SYSTEM (CSS — Theme-Safe High Contrast)
# =============================================================================
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --dp-navy: #0b1628;
    --dp-navy-surface: #13223b;
    --dp-navy-border: rgba(148, 163, 184, 0.16);
    --dp-ink: #0f172a;
    --dp-ink-body: #1e293b;
    --dp-slate-700: #334155;
    --dp-slate-600: #475569;
    --dp-slate-500: #64748b;
    --dp-border: #e2e8f0;
    --dp-border-strong: #cbd5e1;
    --dp-canvas: #f5f7fb;
    --dp-surface: #ffffff;
    --dp-primary: #2563eb;
    --dp-primary-dark: #1d4ed8;
    --dp-primary-soft: #eff6ff;
    --dp-primary-border: #bfdbfe;
    --dp-success-bg: #dcfce7;
    --dp-success-fg: #166534;
    --dp-success-bd: #86efac;
    --dp-warn-bg: #fef3c7;
    --dp-warn-fg: #92400e;
    --dp-warn-bd: #fcd34d;
}

@keyframes dpFadeUp {
    from { opacity: 0; transform: translateY(6px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* --- Base & Layout --- */
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background: var(--dp-canvas) !important;
    color: var(--dp-ink) !important;
    overflow-x: hidden;
}

header[data-testid="stHeader"] {
    background: var(--dp-navy) !important;
    border-bottom: 1px solid var(--dp-navy-border);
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

[data-testid="stMainBlockContainer"],
.block-container {
    width: 100% !important;
    max-width: 1200px !important;
    margin: 0 auto !important;
    padding: 4.6rem 1.5rem 6rem 1.5rem !important;
    box-sizing: border-box !important;
}
.dp-topbar,
.dp-hero {
    scroll-margin-top: 5rem;
}

section[data-testid="stMain"] [data-testid="stVerticalBlock"] {
    gap: 0.85rem !important;
}

/* Force crisp dark text across main light canvas (overrides browser Dark Theme) */
section[data-testid="stMain"] [data-testid="stMarkdownContainer"],
section[data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stMain"] [data-testid="stMarkdownContainer"] li,
section[data-testid="stMain"] [data-testid="stMarkdownContainer"] span,
section[data-testid="stMain"] [data-testid="stMarkdownContainer"] strong,
section[data-testid="stMain"] [data-testid="stMarkdownContainer"] em,
section[data-testid="stMain"] [data-testid="stMarkdownContainer"] h1,
section[data-testid="stMain"] [data-testid="stMarkdownContainer"] h2,
section[data-testid="stMain"] [data-testid="stMarkdownContainer"] h3,
section[data-testid="stMain"] [data-testid="stMarkdownContainer"] h4,
section[data-testid="stMain"] label {
    color: var(--dp-ink-body) !important;
}
section[data-testid="stMain"] [data-testid="stMarkdownContainer"] strong {
    color: var(--dp-ink) !important;
}
section[data-testid="stMain"] [data-testid="stMarkdownContainer"] code {
    background: #eff6ff !important;
    color: #1e40af !important;
    border: 1px solid #bfdbfe !important;
    border-radius: 5px !important;
    padding: 0.08rem 0.35rem !important;
    font-size: 0.86em !important;
}
section[data-testid="stMain"] [data-testid="stMarkdownContainer"] a {
    color: var(--dp-primary) !important;
    text-decoration: underline !important;
}
section[data-testid="stMain"] [data-testid="stMarkdownContainer"] blockquote {
    border-left: 3px solid var(--dp-primary) !important;
    background: #f8fafc !important;
    padding: 0.5rem 0.9rem !important;
    border-radius: 0 8px 8px 0 !important;
    color: var(--dp-slate-700) !important;
}

/* --- Sidebar (collapsible + dark theme readable) --- */
section[data-testid="stSidebar"] {
    background: var(--dp-navy) !important;
    border-right: 1px solid var(--dp-navy-border);
    transition: width 0.2s ease, min-width 0.2s ease, transform 0.2s ease !important;
}
section[data-testid="stSidebar"][aria-expanded="true"] {
    width: 280px !important;
    min-width: 280px !important;
    max-width: 280px !important;
}
section[data-testid="stSidebar"][aria-expanded="false"] {
    width: 0 !important;
    min-width: 0 !important;
    max-width: 0 !important;
    overflow: hidden !important;
    border-right: none !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"],
section[data-testid="stSidebar"] > div:first-child {
    padding: 0.95rem 1rem 1rem 1rem !important;
    overflow-y: auto !important;
    overflow-x: hidden !important;
}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 0.6rem !important;
}

/* Reopen / collapse button visibility */
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="stSidebarCollapseButton"] button {
    color: #f8fafc !important;
    background: transparent !important;
}
[data-testid="stSidebarCollapsedControl"] button svg,
[data-testid="stSidebarCollapseButton"] button svg {
    fill: #f8fafc !important;
    color: #f8fafc !important;
}

/* Sidebar typography */
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stCaption,
section[data-testid="stSidebar"] [data-testid="stCheckbox"] label p,
section[data-testid="stSidebar"] [data-testid="stCheckbox"] span {
    color: #e2e8f0 !important;
    font-size: 0.82rem !important;
    margin-bottom: 0 !important;
}
section[data-testid="stSidebar"] [data-testid="stCheckbox"] input:disabled + div p,
section[data-testid="stSidebar"] [data-testid="stCheckbox"] label:has(input:disabled) p {
    color: #94a3b8 !important;
}
section[data-testid="stSidebar"] svg {
    color: #cbd5e1 !important;
    fill: #cbd5e1 !important;
}
section[data-testid="stSidebar"] hr {
    margin: 0.4rem 0 !important;
    border-color: var(--dp-navy-border) !important;
}

.dp-sb-header {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    padding-bottom: 0.65rem;
    border-bottom: 1px solid var(--dp-navy-border);
}
.dp-sb-logo {
    width: 34px;
    height: 34px;
    flex-shrink: 0;
    border-radius: 10px;
    background: linear-gradient(135deg, #3b82f6 0%, #6366f1 100%);
    color: #ffffff;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1rem;
    font-weight: 800;
}
.dp-sb-brand {
    font-size: 1.05rem;
    font-weight: 800;
    color: #f8fafc;
    line-height: 1.15;
}
.dp-sb-sub {
    font-size: 0.72rem;
    color: #93c5fd;
    margin-top: 2px;
}
.dp-sb-section {
    display: block !important;
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94a3b8;
    line-height: 1.35 !important;
    margin: 0.55rem 0 0.45rem 0 !important;
    padding: 0 !important;
}
.dp-sb-doc-pill {
    background: var(--dp-navy-surface);
    border: 1px solid var(--dp-navy-border);
    border-radius: 10px;
    padding: 0.55rem 0.72rem;
    font-size: 0.77rem;
    color: #e2e8f0;
    word-break: break-word;
}
.dp-sb-doc-meta {
    font-size: 0.7rem;
    color: #94a3b8;
    margin-top: 2px;
}

/* File uploader inside dark sidebar */
section[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    margin-top: 0.25rem !important;
}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    background: var(--dp-navy-surface) !important;
    border: 1px dashed rgba(148, 163, 184, 0.4) !important;
    border-radius: 10px !important;
    padding: 0.65rem 0.7rem !important;
    flex-direction: column !important;
    align-items: stretch !important;
    gap: 0.45rem !important;
}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"],
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] span,
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] small {
    color: #cbd5e1 !important;
    font-size: 0.74rem !important;
}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
    background: var(--dp-primary) !important;
    border: none !important;
    color: #ffffff !important;
    border-radius: 7px !important;
    width: 100% !important;
}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button:hover {
    background: var(--dp-primary-dark) !important;
}
section[data-testid="stSidebar"] [data-testid="stFileUploaderFile"],
section[data-testid="stSidebar"] [data-testid="stFileUploaderFileName"],
section[data-testid="stSidebar"] [data-testid="stFileUploaderFile"] small {
    color: #e2e8f0 !important;
}

/* API status pills */
.dp-sb-status-ok,
.dp-sb-status-warn {
    display: flex;
    align-items: center;
    gap: 0.4rem;
    width: 100%;
    box-sizing: border-box;
    font-size: 0.74rem;
    font-weight: 600;
    border-radius: 9px;
    padding: 0.45rem 0.7rem;
    margin-bottom: 0.35rem !important;
}
.dp-sb-status-ok {
    color: #86efac;
    background: rgba(22, 163, 74, 0.14);
    border: 1px solid rgba(74, 222, 128, 0.28);
}
.dp-sb-status-warn {
    color: #fde68a;
    background: rgba(217, 119, 6, 0.16);
    border: 1px solid rgba(251, 191, 36, 0.3);
}

/* Expander inside dark sidebar */
section[data-testid="stSidebar"] [data-testid="stExpander"],
section[data-testid="stSidebar"] [data-testid="stExpander"] details {
    background: var(--dp-navy-surface) !important;
    border: 1px solid var(--dp-navy-border) !important;
    border-radius: 10px !important;
    overflow: hidden !important;
}
section[data-testid="stSidebar"] [data-testid="stExpander"] summary,
section[data-testid="stSidebar"] [data-testid="stExpander"] summary span,
section[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover {
    background: transparent !important;
    color: #e2e8f0 !important;
    font-size: 0.78rem !important;
}
section[data-testid="stSidebar"] [data-testid="stExpanderDetails"] {
    padding: 0.4rem 0.65rem 0.65rem 0.65rem !important;
}

/* Password input inside dark sidebar */
section[data-testid="stSidebar"] [data-testid="stTextInput"] > div,
section[data-testid="stSidebar"] [data-testid="stTextInput"] div[data-baseweb="input"],
section[data-testid="stSidebar"] [data-testid="stTextInput"] div[data-baseweb="base-input"] {
    background: rgba(15, 23, 42, 0.75) !important;
    border: 1px solid rgba(148, 163, 184, 0.28) !important;
    border-radius: 8px !important;
    box-shadow: none !important;
}
section[data-testid="stSidebar"] [data-testid="stTextInput"] input {
    background: transparent !important;
    border: none !important;
    color: #f8fafc !important;
}
section[data-testid="stSidebar"] [data-testid="stTextInput"] button {
    background: transparent !important;
    border: none !important;
}

/* Sidebar action buttons */
section[data-testid="stSidebar"] .stButton > button,
section[data-testid="stSidebar"] .stDownloadButton > button {
    background: rgba(255, 255, 255, 0.06) !important;
    color: #f1f5f9 !important;
    border: 1px solid rgba(148, 163, 184, 0.25) !important;
    border-radius: 9px !important;
    font-size: 0.8rem !important;
    font-weight: 600 !important;
}
section[data-testid="stSidebar"] .stButton > button:hover,
section[data-testid="stSidebar"] .stDownloadButton > button:hover {
    background: rgba(255, 255, 255, 0.12) !important;
    border-color: rgba(191, 219, 254, 0.45) !important;
}

.dp-sb-footer {
    font-size: 0.71rem;
    color: #64748b;
    text-align: center;
    padding-top: 0.5rem;
    border-top: 1px solid var(--dp-navy-border);
}
.dp-sb-footer strong { color: #cbd5e1; }

/* --- Top Navbar --- */
.dp-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    background: var(--dp-surface);
    border: 1px solid var(--dp-border);
    border-radius: 12px;
    padding: 0.65rem 1.15rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}
.dp-brand-left { display: flex; align-items: center; gap: 0.55rem; }
.dp-brand-logo {
    width: 30px; height: 30px; border-radius: 8px;
    background: linear-gradient(135deg, var(--dp-primary) 0%, #4f46e5 100%);
    color: #ffffff; display: flex; align-items: center; justify-content: center;
    font-size: 0.92rem; font-weight: 800;
}
.dp-brand-name { font-size: 1.02rem; font-weight: 800; color: var(--dp-ink); }
.dp-brand-tag {
    font-size: 0.68rem; font-weight: 700; color: var(--dp-primary-dark);
    background: var(--dp-primary-soft); border: 1px solid var(--dp-primary-border);
    padding: 0.1rem 0.5rem; border-radius: 999px;
}
.dp-nav-links { display: flex; gap: 1.15rem; font-size: 0.82rem; font-weight: 600; color: var(--dp-slate-500); }
.dp-nav-active { color: var(--dp-primary); border-bottom: 2px solid var(--dp-primary); padding-bottom: 0.12rem; }

/* --- Hero Banner --- */
.dp-hero {
    background: linear-gradient(135deg, #0b1628 0%, #162a4a 48%, #1d4ed8 100%);
    border-radius: 16px;
    padding: 1.45rem 1.7rem;
    box-shadow: 0 12px 28px rgba(15, 23, 42, 0.12);
}
.dp-hero-eyebrow {
    display: inline-block;
    font-size: 0.68rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em;
    color: #bfdbfe !important;
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(191, 219, 254, 0.3);
    border-radius: 999px; padding: 0.18rem 0.65rem; margin-bottom: 0.5rem;
}
.dp-hero-title {
    font-size: 1.68rem; font-weight: 800; line-height: 1.18;
    margin: 0 0 0.38rem 0; color: #ffffff !important;
}
.dp-hero-desc,
section[data-testid="stMain"] .dp-hero .dp-hero-desc {
    display: block !important;
    visibility: visible !important;
    opacity: 1 !important;
    font-size: 0.92rem !important;
    color: #e2e8f0 !important;
    max-width: 780px;
    line-height: 1.55 !important;
    margin: 0 0 1rem 0 !important;
}
.dp-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.65rem;
}
.dp-kpi-card {
    background: rgba(255, 255, 255, 0.09);
    border: 1px solid rgba(255, 255, 255, 0.18);
    border-radius: 11px;
    padding: 0.62rem 0.85rem;
    transition: transform 0.15s ease, background 0.15s ease, border-color 0.15s ease;
}
.dp-kpi-card:hover {
    transform: translateY(-2px);
    background: rgba(255, 255, 255, 0.15);
    border-color: rgba(191, 219, 254, 0.45);
}
.dp-kpi-label { font-size: 0.68rem; color: #bfdbfe !important; margin-bottom: 0.14rem; }
.dp-kpi-val { font-size: 0.84rem; font-weight: 700; color: #ffffff !important; }

/* --- Tabs --- */
section[data-testid="stMain"] div[data-baseweb="tab-list"] {
    border-bottom: 1px solid var(--dp-border) !important;
    gap: 0.5rem;
    margin-bottom: 0.35rem;
}
section[data-testid="stMain"] button[role="tab"],
section[data-testid="stMain"] button[data-baseweb="tab"] {
    border-radius: 8px 8px 0 0 !important;
    padding: 0.5rem 0.9rem !important;
    opacity: 1 !important;
}
section[data-testid="stMain"] button[role="tab"]:hover,
section[data-testid="stMain"] button[data-baseweb="tab"]:hover {
    background: rgba(37, 99, 235, 0.06) !important;
}
section[data-testid="stMain"] button[role="tab"],
section[data-testid="stMain"] button[data-baseweb="tab"],
section[data-testid="stMain"] button[role="tab"] p,
section[data-testid="stMain"] button[data-baseweb="tab"] p,
section[data-testid="stMain"] button[role="tab"] span {
    color: #475569 !important;
    opacity: 1 !important;
    font-weight: 600 !important;
}
section[data-testid="stMain"] button[role="tab"][aria-selected="true"],
section[data-testid="stMain"] button[data-baseweb="tab"][aria-selected="true"],
section[data-testid="stMain"] button[role="tab"][aria-selected="true"] p,
section[data-testid="stMain"] button[data-baseweb="tab"][aria-selected="true"] p,
section[data-testid="stMain"] button[role="tab"][aria-selected="true"] span {
    color: #2563eb !important;
    font-weight: 700 !important;
}
section[data-testid="stMain"] div[data-baseweb="tab-highlight"] {
    background-color: #2563eb !important;
}

/* --- Document Card --- */
.dp-doc-card {
    background: var(--dp-surface);
    border: 1px solid var(--dp-border);
    border-left: 4px solid var(--dp-primary);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.85rem;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    transition: box-shadow 0.15s ease, border-color 0.15s ease;
}
.dp-doc-card:hover {
    border-color: var(--dp-primary-border);
    box-shadow: 0 6px 16px rgba(37, 99, 235, 0.08);
}
.dp-doc-header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 0.5rem; }
.dp-doc-title { font-size: 0.96rem; font-weight: 700; color: var(--dp-ink); }
.dp-doc-sub { font-size: 0.78rem; color: var(--dp-slate-500); margin: 0.25rem 0 0.5rem 0; }
.dp-doc-preview {
    font-size: 0.83rem; color: var(--dp-slate-700); background: #f8fafc;
    border: 1px solid var(--dp-border); border-radius: 8px; padding: 0.62rem 0.82rem; line-height: 1.5;
}
.dp-doc-hint { font-size: 0.77rem; color: var(--dp-slate-600); margin-top: 0.5rem; }
.dp-badge-ok {
    display: inline-flex; align-items: center; gap: 0.3rem;
    font-size: 0.71rem; font-weight: 700; color: var(--dp-success-fg);
    background: var(--dp-success-bg); border: 1px solid var(--dp-success-bd);
    border-radius: 999px; padding: 0.18rem 0.65rem;
}

/* --- Quick Prompt & Follow-Up Buttons --- */
div[data-testid="stHorizontalBlock"] .stButton > button {
    background: var(--dp-surface) !important;
    color: var(--dp-ink) !important;
    border: 1px solid var(--dp-border-strong) !important;
    border-radius: 10px !important;
    font-size: 0.81rem !important;
    font-weight: 600 !important;
    padding: 0.6rem 0.85rem !important;
    text-align: left !important;
    white-space: normal !important;
    height: auto !important;
    min-height: 3.2rem !important;
    line-height: 1.35 !important;
    transition: transform 0.12s ease, border-color 0.15s ease, background 0.15s ease;
}
div[data-testid="stHorizontalBlock"] .stButton > button p,
div[data-testid="stHorizontalBlock"] .stButton > button span {
    color: var(--dp-ink) !important;
}
div[data-testid="stHorizontalBlock"] .stButton > button:hover {
    transform: translateY(-1px);
    border-color: var(--dp-primary) !important;
    color: var(--dp-primary) !important;
    background: var(--dp-primary-soft) !important;
}
div[data-testid="stHorizontalBlock"] .stButton > button:hover p,
div[data-testid="stHorizontalBlock"] .stButton > button:hover span {
    color: var(--dp-primary) !important;
}

.dp-followup-label {
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--dp-slate-500) !important;
    margin: 0.25rem 0 0.15rem 0;
}

/* --- Chat Bubbles (High-Contrast, Theme-Safe) --- */
[data-testid="stChatMessage"] {
    background: var(--dp-surface) !important;
    border: 1px solid var(--dp-border) !important;
    border-left: 4px solid var(--dp-primary) !important;
    border-radius: 14px !important;
    padding: 1rem 1.25rem !important;
    margin-bottom: 0.85rem !important;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04) !important;
    width: 100% !important;
    box-sizing: border-box !important;
    animation: dpFadeUp 0.22s ease-out;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: var(--dp-primary-soft) !important;
    border-color: var(--dp-primary-border) !important;
    border-left: 4px solid #3b82f6 !important;
}

/* Explicitly force dark readable text inside EVERY chat bubble */
[data-testid="stChatMessage"] [data-testid="stChatMessageContent"],
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"],
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] span,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] div,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] em,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h1,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h2,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h3,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h4 {
    color: var(--dp-ink-body) !important;
    opacity: 1 !important;
    font-size: 0.94rem;
    line-height: 1.62;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] strong {
    color: var(--dp-ink) !important;
    font-weight: 700 !important;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stMarkdownContainer"] p,
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stMarkdownContainer"] span {
    color: #0f172a !important;
    font-weight: 500 !important;
}

/* Message header row: Role + timestamp + grounded badge */
.dp-msg-meta {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 0.42rem;
}
.dp-msg-role {
    font-size: 0.78rem;
    font-weight: 700;
    color: var(--dp-ink) !important;
}
.dp-msg-time {
    font-size: 0.71rem;
    color: var(--dp-slate-500) !important;
}
.dp-pill-grounded,
.dp-pill-miss,
.dp-pill-latency {
    display: inline-flex;
    align-items: center;
    gap: 0.25rem;
    font-size: 0.68rem;
    font-weight: 700;
    border-radius: 999px;
    padding: 0.1rem 0.5rem;
}
.dp-pill-grounded {
    color: var(--dp-success-fg) !important;
    background: var(--dp-success-bg);
    border: 1px solid var(--dp-success-bd);
}
.dp-pill-miss {
    color: var(--dp-warn-fg) !important;
    background: var(--dp-warn-bg);
    border: 1px solid var(--dp-warn-bd);
}
.dp-pill-latency {
    color: var(--dp-slate-600) !important;
    background: #f1f5f9;
    border: 1px solid var(--dp-border);
}

/* Source citations bar */
.dp-source-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.4rem;
    margin: 0.75rem 0 0.6rem 0;
    padding-top: 0.65rem;
    border-top: 1px dashed var(--dp-border);
}
.dp-source-label { font-size: 0.76rem; font-weight: 600; color: var(--dp-slate-600) !important; }
.dp-page-pill {
    font-size: 0.72rem; font-weight: 700; color: var(--dp-primary-dark) !important;
    background: var(--dp-primary-soft); border: 1px solid var(--dp-primary-border);
    border-radius: 999px; padding: 0.15rem 0.62rem;
}
.dp-source-file-tag { font-size: 0.72rem; color: var(--dp-slate-500) !important; margin-left: auto; }

/* Excerpt expander (explicit dark ink in both Light & Dark theme) */
section[data-testid="stMain"] [data-testid="stExpander"],
section[data-testid="stMain"] [data-testid="stExpander"] details {
    width: 100% !important;
    background: var(--dp-surface) !important;
    border: 1px solid var(--dp-border-strong) !important;
    border-radius: 10px !important;
    box-shadow: none !important;
    overflow: hidden !important;
}
section[data-testid="stMain"] [data-testid="stExpander"] summary,
section[data-testid="stMain"] [data-testid="stExpander"] summary p,
section[data-testid="stMain"] [data-testid="stExpander"] summary span,
section[data-testid="stMain"] [data-testid="stExpander"] summary div {
    background: #f1f5f9 !important;
    color: var(--dp-ink) !important;
    opacity: 1 !important;
    font-weight: 600 !important;
    font-size: 0.83rem !important;
}
section[data-testid="stMain"] [data-testid="stExpander"] summary {
    padding: 0.6rem 0.9rem !important;
}
section[data-testid="stMain"] [data-testid="stExpander"] summary:hover {
    background: #e2e8f0 !important;
}
section[data-testid="stMain"] [data-testid="stExpander"] summary svg {
    color: var(--dp-slate-700) !important;
    fill: var(--dp-slate-700) !important;
}
section[data-testid="stMain"] [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
    padding: 12px !important;
    background: var(--dp-surface) !important;
}
.dp-excerpt-list { display: flex; flex-direction: column; gap: 12px; }
.dp-excerpt-card {
    background: #f8fafc; border: 1px solid var(--dp-border);
    border-left: 4px solid var(--dp-primary); border-radius: 10px;
    padding: 14px 16px; text-align: left;
}
.dp-excerpt-header { display: flex; justify-content: space-between; gap: 0.4rem; margin-bottom: 8px; }
.dp-excerpt-badge {
    font-size: 0.72rem; font-weight: 700; color: var(--dp-primary-dark) !important;
    background: var(--dp-primary-soft); border: 1px solid var(--dp-primary-border);
    border-radius: 6px; padding: 0.16rem 0.52rem;
}
.dp-excerpt-file { font-size: 0.71rem; color: var(--dp-slate-500) !important; }
.dp-excerpt-body p.dp-excerpt-text {
    margin: 0 0 8px 0 !important; font-size: 0.84rem !important;
    line-height: 1.55 !important; color: var(--dp-slate-700) !important;
}
.dp-excerpt-body p.dp-excerpt-text:last-child { margin-bottom: 0 !important; }

/* --- Bottom Chat Dock (cleared from Streamlit Cloud bottom-right badge) --- */
[data-testid="stBottom"],
[data-testid="stBottom"] > div,
[data-testid="stBottom"] > div > div {
    background: var(--dp-canvas) !important;
    border-top: none !important;
    box-shadow: none !important;
    padding-top: 0.35rem !important;
    padding-bottom: 0.4rem !important;
    min-height: 0 !important;
}
[data-testid="stBottomBlockContainer"] {
    width: 100% !important;
    max-width: 1200px !important;
    margin: 0 auto !important;
    padding: 0 6.5rem 0.65rem 1.5rem !important;
    background: transparent !important;
    border-top: none !important;
    box-shadow: none !important;
}
[data-testid="stChatInput"],
[data-testid="stChatInput"] > div {
    background: var(--dp-surface) !important;
    box-shadow: none !important;
}
[data-testid="stChatInput"] {
    border: 1.5px solid var(--dp-border-strong) !important;
    border-radius: 14px !important;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05) !important;
}
[data-testid="stChatInput"]:focus-within {
    border-color: var(--dp-primary) !important;
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.14) !important;
}
[data-testid="stChatInput"] textarea {
    color: var(--dp-ink) !important;
    background: var(--dp-surface) !important;
    font-size: 0.92rem !important;
    caret-color: var(--dp-primary) !important;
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
[data-testid="stChatInput"] button:hover { background: var(--dp-primary-dark) !important; }
[data-testid="stChatInput"] button svg { fill: #ffffff !important; color: #ffffff !important; }

/* --- Architecture Cards --- */
.dp-step-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 0.75rem;
}
.dp-step-card {
    background: var(--dp-surface); border: 1px solid var(--dp-border);
    border-radius: 12px; padding: 1rem; transition: transform 0.15s ease, border-color 0.15s ease;
}
.dp-step-card:hover { transform: translateY(-2px); border-color: var(--dp-primary-border); }
.dp-step-num {
    font-size: 0.68rem; font-weight: 800; color: var(--dp-primary-dark);
    background: var(--dp-primary-soft); display: inline-block;
    padding: 0.14rem 0.5rem; border-radius: 999px; margin-bottom: 0.4rem;
}
.dp-step-title { font-size: 0.9rem; font-weight: 700; color: var(--dp-ink); margin-bottom: 0.25rem; }
.dp-step-desc { font-size: 0.8rem; color: var(--dp-slate-600); line-height: 1.5; }

.dp-empty-box {
    background: var(--dp-surface); border: 2px dashed var(--dp-border-strong);
    border-radius: 14px; padding: 2rem 1.25rem; text-align: center;
}

/* --- Responsive --- */
@media (max-width: 768px) {
    [data-testid="stMainBlockContainer"],
    .block-container { padding: 4.2rem 0.85rem 5.5rem 0.85rem !important; }
    [data-testid="stBottomBlockContainer"] { padding: 0 0.85rem 0.5rem 0.85rem !important; }
    .dp-nav-links { display: none; }
    .dp-hero { padding: 1.15rem 1rem; border-radius: 14px; }
    .dp-hero-title { font-size: 1.35rem; }
    .dp-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.5rem; }
    .dp-source-file-tag { margin-left: 0; width: 100%; }
}
</style>
"""


def inject_styles() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# =============================================================================
# 3. SCHEMA & PROMPT TEMPLATE
# =============================================================================
class RAGResponse(BaseModel):
    answer: str = Field(
        description="Clear, well-structured answer grounded strictly in the provided context."
    )
    found_in_context: bool = Field(
        description="True if the answer was found in the context, False otherwise."
    )


RAG_PROMPT = ChatPromptTemplate.from_template(
    """You are DocuPulse AI, a helpful and reliable document intelligence assistant.
Answer the user's question using ONLY the context below.
Use clear Markdown (short paragraphs, bold key terms, or bullet points) so the answer is easy to scan.
If the answer is not in the context, say "I could not find this information in the provided document." and set found_in_context to False.

Context:
{context}

Question:
{question}
"""
)


# =============================================================================
# 4. UTILITY HELPERS
# =============================================================================
def clean_display_name(filename: str) -> str:
    """Normalize accidental duplicate .pdf suffixes or trailing dots."""
    name = filename.strip().rstrip(".")
    if re.search(r"(\.pdf)+$", name, flags=re.IGNORECASE):
        return re.sub(r"(\.pdf)+$", ".pdf", name, flags=re.IGNORECASE)
    return name


def clean_excerpt_text(text: str, max_chars: int = 480) -> str:
    """Collapse jagged PDF line breaks inside paragraphs while preserving paragraph breaks."""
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


def get_api_key(sidebar_key: str) -> tuple[str | None, str]:
    """Resolve Gemini API key from sidebar input, env vars, or Streamlit secrets."""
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


def is_greeting(text: str) -> bool:
    """Detect short casual greetings so the bot responds warmly instead of failing retrieval."""
    cleaned = re.sub(r"[^a-zA-Z\s]", "", text).strip().lower()
    return cleaned in GREETING_WORDS


def current_timestamp() -> str:
    return datetime.now().strftime("%I:%M %p").lstrip("0")


def export_chat_markdown(messages: list[dict], doc_name: str) -> str:
    """Build a clean Markdown export of the conversation."""
    lines = [f"# DocuPulse AI Chat — {doc_name}", ""]
    for msg in messages:
        role_label = "You" if msg["role"] == "user" else "DocuPulse AI"
        ts = f" ({msg['timestamp']})" if msg.get("timestamp") else ""
        lines.append(f"### {role_label}{ts}")
        lines.append(msg["content"])
        if msg.get("sources"):
            pages = ", ".join(f"Page {p}" for p in msg["sources"])
            lines.append(f"\n*Cited from: {pages}*")
        lines.append("")
    return "\n".join(lines)


# =============================================================================
# 5. RAG PIPELINE
# =============================================================================
@st.cache_resource(show_spinner="Loading embedding model...")
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)


def build_vector_store(pdf_path: str):
    """Load PDF pages, chunk text, index into FAISS, and return retriever + stats."""
    embeddings = get_embeddings()
    loader = PyPDFLoader(pdf_path)
    pages = list(loader.lazy_load())

    first_text = " ".join(p.page_content.strip() for p in pages[:2] if p.page_content).strip()
    preview = clean_excerpt_text(first_text, max_chars=260)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(pages)
    if not chunks:
        raise ValueError("No extractable text was found in this PDF.")

    vector_store = None
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i : i + BATCH_SIZE]
        if vector_store is None:
            vector_store = FAISS.from_documents(batch, embeddings)
        else:
            vector_store.add_documents(batch)
        time.sleep(0.15)

    retriever = vector_store.as_retriever(search_kwargs={"k": RETRIEVER_K})
    return retriever, len(pages), len(chunks), preview


def format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def ask_pdf(question: str, retriever, api_key: str, active_doc_name: str) -> dict:
    """Retrieve relevant chunks and generate a strictly grounded response with metadata."""
    start = time.perf_counter()

    if is_greeting(question):
        return {
            "answer": (
                f"Hi! I'm **DocuPulse AI**, ready to answer questions about "
                f"**{active_doc_name}**.\n\n"
                "Try asking for a summary, key concepts, definitions, or specific takeaways — "
                "I'll cite the exact page numbers for every answer."
            ),
            "source_pages": [],
            "excerpts": [],
            "source_file": active_doc_name,
            "found": True,
            "is_greeting": True,
            "latency": round(time.perf_counter() - start, 2),
            "error": None,
        }

    docs = retriever.invoke(question)
    if not docs:
        return {
            "answer": "No relevant sections were found in this PDF.",
            "source_pages": [],
            "excerpts": [],
            "source_file": active_doc_name,
            "found": False,
            "is_greeting": False,
            "latency": round(time.perf_counter() - start, 2),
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
        messages = RAG_PROMPT.invoke({"context": context, "question": question})
        response = structured_llm.invoke(messages)

        return {
            "answer": response.answer,
            "source_pages": pages if response.found_in_context else [],
            "excerpts": excerpts if response.found_in_context else [],
            "source_file": active_doc_name,
            "found": response.found_in_context,
            "is_greeting": False,
            "latency": round(time.perf_counter() - start, 2),
            "error": None,
        }
    except Exception as exc:
        error_text = str(exc)
        if "429" in error_text or "RESOURCE_EXHAUSTED" in error_text:
            return {
                "answer": (
                    "Free-tier API quota reached. Please wait a minute or paste "
                    "your own Gemini API key in the sidebar."
                ),
                "source_pages": [],
                "excerpts": [],
                "source_file": active_doc_name,
                "found": False,
                "is_greeting": False,
                "latency": round(time.perf_counter() - start, 2),
                "error": "rate_limit",
            }
        return {
            "answer": f"Unable to generate response: `{error_text}`",
            "source_pages": [],
            "excerpts": [],
            "source_file": active_doc_name,
            "found": False,
            "is_greeting": False,
            "latency": round(time.perf_counter() - start, 2),
            "error": "general",
        }


# =============================================================================
# 6. UI COMPONENTS
# =============================================================================
def render_sidebar(sample_available: bool, sample_display_name: str):
    """Render sidebar controls and return (uploaded_file, use_sample, user_api_key)."""
    with st.sidebar:
        st.markdown(
            f"""
            <div class="dp-sb-header">
                <div class="dp-sb-logo">D</div>
                <div>
                    <div class="dp-sb-brand">{html.escape(APP_TITLE)}</div>
                    <div class="dp-sb-sub">{html.escape(APP_SUBTITLE)}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="dp-sb-section">Document Source</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Upload a PDF",
            type=["pdf"],
            label_visibility="collapsed",
            help="Upload your own PDF to replace the built-in guide.",
        )

        if sample_available:
            use_sample = st.checkbox(
                "Use built-in sample guide",
                value=uploaded_file is None,
                disabled=uploaded_file is None,
                help=f"Loads {sample_display_name} automatically.",
            )
        else:
            use_sample = False
            st.caption("No sample PDF found in `data/`. Upload a PDF above.")

        if st.session_state.retriever is not None:
            sb_doc_label = clean_display_name(st.session_state.active_doc_name)
            st.markdown(
                f'<div class="dp-sb-doc-pill">'
                f'📄 <strong>{html.escape(sb_doc_label)}</strong>'
                f'<div class="dp-sb-doc-meta">'
                f'{st.session_state.num_pages} pages • {st.session_state.num_chunks} chunks ready'
                f'</div></div>',
                unsafe_allow_html=True,
            )

        st.divider()
        st.markdown('<div class="dp-sb-section">API Status</div>', unsafe_allow_html=True)

        env_or_secret_key, env_source = get_api_key("")
        user_api_key = ""

        if env_or_secret_key:
            st.markdown(
                f'<div class="dp-sb-status-ok">● Connected • {html.escape(env_source)}</div>',
                unsafe_allow_html=True,
            )
            with st.expander("Use custom API key", expanded=False):
                user_api_key = st.text_input(
                    "Gemini API Key",
                    type="password",
                    placeholder="AIza...",
                    label_visibility="collapsed",
                )
        else:
            st.markdown(
                '<div class="dp-sb-status-warn">● Missing GOOGLE_API_KEY</div>',
                unsafe_allow_html=True,
            )
            user_api_key = st.text_input(
                "Gemini API Key",
                type="password",
                placeholder="Paste AIza... key",
            )

        st.divider()
        msg_count = len(st.session_state.messages)
        if msg_count > 0:
            st.caption(f"💬 {msg_count} messages in this session")
            export_md = export_chat_markdown(
                st.session_state.messages,
                clean_display_name(st.session_state.active_doc_name),
            )
            st.download_button(
                "Export chat (.md)",
                data=export_md,
                file_name="docupulse_chat.md",
                mime="text/markdown",
                use_container_width=True,
            )

        if st.button("Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.markdown(
            f'<div class="dp-sb-footer">Built by <strong>{html.escape(AUTHOR_NAME)}</strong></div>',
            unsafe_allow_html=True,
        )

    return uploaded_file, use_sample, user_api_key


def render_navbar() -> None:
    st.markdown(
        f"""
        <div class="dp-topbar">
            <div class="dp-brand-left">
                <div class="dp-brand-logo">D</div>
                <div class="dp-brand-name">{html.escape(APP_TITLE)}</div>
                <span class="dp-brand-tag">{html.escape(APP_VERSION)}</span>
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


def render_hero() -> None:
    st.markdown(
        """
        <div class="dp-hero">
            <div class="dp-hero-eyebrow">DocuPulse AI · Retrieval-Augmented Generation</div>
            <div class="dp-hero-title">Ask Anything Inside Your PDF.</div>
            <div class="dp-hero-desc">
                Start chatting immediately with the pre-loaded guide below—or upload your own PDF
                in the sidebar for grounded answers with exact page citations.
            </div>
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


def render_architecture_tab() -> None:
    cards = "".join(
        f'<div class="dp-step-card">'
        f'<div class="dp-step-num">{num}</div>'
        f'<div class="dp-step-title">{title}</div>'
        f'<div class="dp-step-desc">{desc}</div>'
        f'</div>'
        for num, title, desc in ARCHITECTURE_STEPS
    )
    st.markdown(f'<div class="dp-step-grid">{cards}</div>', unsafe_allow_html=True)


def render_empty_state() -> None:
    st.markdown(
        '<div class="dp-empty-box"><div style="font-size:2.2rem;">📄</div>'
        '<h3>No document loaded yet</h3><p>Upload any PDF from the sidebar to start.</p></div>',
        unsafe_allow_html=True,
    )


def render_document_card(
    doc_name: str,
    is_sample: bool,
    num_pages: int,
    num_chunks: int,
    preview: str,
) -> None:
    source_tag = "Pre-loaded demo file" if is_sample else "Uploaded file"
    preview_html = (
        f'<div class="dp-doc-preview"><strong>Inside this file:</strong> {html.escape(preview)}</div>'
        if preview
        else ""
    )
    switch_hint = (
        "You can continue asking questions about this pre-loaded PDF below, or upload a new PDF in the sidebar anytime."
        if is_sample
        else "You are chatting with your uploaded PDF. Clear it in the sidebar to switch back to the built-in guide."
    )
    st.markdown(
        f"""
        <div class="dp-doc-card">
            <div class="dp-doc-header">
                <div class="dp-doc-title">📎 {html.escape(doc_name)}</div>
                <span class="dp-badge-ok">● Ready • {source_tag}</span>
            </div>
            <div class="dp-doc-sub">{num_pages} pages scanned • {num_chunks} chunks indexed in FAISS</div>
            {preview_html}
            <div class="dp-doc-hint">💡 {switch_hint}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_quick_prompts() -> None:
    st.markdown("**Quick prompts to start the conversation:**")
    cols = st.columns(len(QUICK_PROMPTS))
    for col, text in zip(cols, QUICK_PROMPTS):
        if col.button(f"✨ {text}", key=f"qp_{text[:20]}", use_container_width=True):
            st.session_state.pending_question = text
            st.rerun()


def render_follow_up_prompts() -> None:
    st.markdown('<div class="dp-followup-label">Suggested follow-ups</div>', unsafe_allow_html=True)
    cols = st.columns(len(FOLLOW_UP_PROMPTS))
    for col, text in zip(cols, FOLLOW_UP_PROMPTS):
        if col.button(f"↪ {text}", key=f"fu_{len(st.session_state.messages)}_{text[:16]}", use_container_width=True):
            st.session_state.pending_question = text
            st.rerun()


def render_message_meta(role: str, timestamp: str = "", found: bool | None = None, latency: float | None = None, is_greeting_msg: bool = False) -> None:
    role_label = "You" if role == "user" else "DocuPulse AI"
    ts_html = f'<span class="dp-msg-time">· {html.escape(timestamp)}</span>' if timestamp else ""
    badges = ""
    if role == "assistant":
        if is_greeting_msg:
            badges += '<span class="dp-pill-grounded">● Ready</span>'
        elif found is True:
            badges += '<span class="dp-pill-grounded">● Grounded</span>'
        elif found is False:
            badges += '<span class="dp-pill-miss">● Not in document</span>'
        if latency is not None and not is_greeting_msg:
            badges += f'<span class="dp-pill-latency">⏱ {latency:.1f}s</span>'

    st.markdown(
        f'<div class="dp-msg-meta">'
        f'<span class="dp-msg-role">{role_label}</span>'
        f'{ts_html}{badges}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_sources(
    source_pages: list[int],
    excerpts: list[dict] | None = None,
    source_file: str | None = None,
) -> None:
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
            f'{pills}{file_tag}</div>',
            unsafe_allow_html=True,
        )

    if excerpts:
        with st.expander(f"View {len(excerpts)} retrieved source excerpts"):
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
                    f'{file_html}</div>'
                    f'<div class="dp-excerpt-body">{body_html}</div>'
                    f'</div>'
                )
            st.markdown(
                f'<div class="dp-excerpt-list">{"".join(cards_html)}</div>',
                unsafe_allow_html=True,
            )


def render_chat_history(messages: list[dict], fallback_doc_name: str) -> None:
    for msg in messages:
        avatar = "🧑" if msg["role"] == "user" else "📘"
        with st.chat_message(msg["role"], avatar=avatar):
            render_message_meta(
                role=msg["role"],
                timestamp=msg.get("timestamp", ""),
                found=msg.get("found"),
                latency=msg.get("latency"),
                is_greeting_msg=msg.get("is_greeting", False),
            )
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_sources(
                    msg.get("sources", []),
                    msg.get("excerpts", []),
                    msg.get("source_file", fallback_doc_name),
                )


# =============================================================================
# 7. SESSION STATE & APP ORCHESTRATION
# =============================================================================
def init_session_state() -> None:
    defaults = {
        "messages": [],
        "active_source": None,
        "active_doc_name": PREFERRED_PDF_NAME,
        "retriever": None,
        "pending_question": None,
        "doc_preview": "",
        "is_sample": False,
        "num_pages": 0,
        "num_chunks": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def resolve_active_document(
    uploaded_file,
    use_sample: bool,
    sample_pdf_path: Path | None,
    sample_display_name: str,
):
    if uploaded_file is not None and not use_sample:
        return (
            f"upload:{uploaded_file.name}:{uploaded_file.size}",
            clean_display_name(uploaded_file.name),
            None,
            False,
        )
    if sample_pdf_path is not None:
        return (
            f"sample:{sample_pdf_path}",
            sample_display_name,
            str(sample_pdf_path),
            True,
        )
    return None, None, None, False


def index_document_if_changed(
    uploaded_file,
    active_source: str | None,
    doc_label: str | None,
    pdf_path: str | None,
    is_sample_doc: bool,
) -> None:
    if not active_source or active_source == st.session_state.active_source:
        return

    temp_path = None
    with st.spinner(f"Indexing **{doc_label}** into FAISS..."):
        try:
            if not is_sample_doc:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.getvalue())
                    temp_path = tmp.name
                pdf_path = temp_path

            retriever, num_pages, num_chunks, preview = build_vector_store(pdf_path)
            st.session_state.retriever = retriever
            st.session_state.active_source = active_source
            st.session_state.active_doc_name = doc_label
            st.session_state.num_pages = num_pages
            st.session_state.num_chunks = num_chunks
            st.session_state.doc_preview = preview
            st.session_state.is_sample = is_sample_doc
            st.session_state.messages = []
        except ValueError as exc:
            st.error(str(exc))
            return
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    st.rerun()


def main() -> None:
    inject_styles()
    init_session_state()

    sample_pdf_path = find_sample_pdf()
    sample_available = sample_pdf_path is not None
    sample_display_name = (
        clean_display_name(sample_pdf_path.name) if sample_pdf_path else PREFERRED_PDF_NAME
    )

    uploaded_file, use_sample, user_api_key = render_sidebar(sample_available, sample_display_name)
    render_navbar()
    render_hero()

    active_source, doc_label, pdf_path, is_sample_doc = resolve_active_document(
        uploaded_file, use_sample, sample_pdf_path, sample_display_name
    )
    index_document_if_changed(uploaded_file, active_source, doc_label, pdf_path, is_sample_doc)

    tab_chat, tab_arch = st.tabs(["💬 Ask Document AI", "⚙️ Pipeline & Architecture"])

    with tab_arch:
        render_architecture_tab()

    active_doc_display = clean_display_name(st.session_state.active_doc_name)

    with tab_chat:
        if st.session_state.retriever is None:
            render_empty_state()
        else:
            render_document_card(
                doc_name=active_doc_display,
                is_sample=st.session_state.is_sample,
                num_pages=st.session_state.num_pages,
                num_chunks=st.session_state.num_chunks,
                preview=st.session_state.doc_preview,
            )
            if not st.session_state.messages:
                render_quick_prompts()
            render_chat_history(st.session_state.messages, active_doc_display)

            last_msg = st.session_state.messages[-1] if st.session_state.messages else None
            if last_msg and last_msg["role"] == "assistant" and last_msg.get("found") and not last_msg.get("is_greeting"):
                render_follow_up_prompts()

    if st.session_state.retriever is None:
        return

    question = st.chat_input(f"Ask a question about {active_doc_display}")
    if st.session_state.pending_question and not question:
        question = st.session_state.pending_question
        st.session_state.pending_question = None

    if not question:
        return

    api_key, _ = get_api_key(user_api_key)
    if not api_key and not is_greeting(question):
        st.error(
            "Missing Gemini API key. Add `GOOGLE_API_KEY = \"your_key\"` under "
            "Streamlit Cloud → Manage app → Settings → Secrets, or paste one in the sidebar."
        )
        st.stop()

    user_ts = current_timestamp()
    st.session_state.messages.append({
        "role": "user",
        "content": question,
        "timestamp": user_ts,
    })

    with tab_chat:
        with st.chat_message("user", avatar="🧑"):
            render_message_meta("user", user_ts)
            st.markdown(question)

        with st.chat_message("assistant", avatar="📘"):
            with st.spinner("Searching document and verifying citations..."):
                result = ask_pdf(
                    question,
                    st.session_state.retriever,
                    api_key or "",
                    active_doc_display,
                )
            assistant_ts = current_timestamp()
            render_message_meta(
                "assistant",
                assistant_ts,
                found=result["found"],
                latency=result["latency"],
                is_greeting_msg=result["is_greeting"],
            )
            st.markdown(result["answer"])
            render_sources(
                result["source_pages"],
                result["excerpts"],
                result["source_file"],
            )

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["source_pages"],
        "excerpts": result["excerpts"],
        "source_file": result["source_file"],
        "found": result["found"],
        "is_greeting": result["is_greeting"],
        "latency": result["latency"],
        "timestamp": assistant_ts,
    })
    st.rerun()


if __name__ == "__main__":
    main()
