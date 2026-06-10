import os
import time
import shutil
import tempfile

import streamlit as st
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

st.set_page_config(
    page_title="MenkarAI – Document Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg   : #050d1a;
    --bg2  : #0a1628;
    --bg3  : #0d1f38;
    --bdr  : #162d4f;
    --cyan : #06b6d4;
    --cyanl: #67e8f9;
    --blue : #3b82f6;
    --ind  : #6366f1;
    --vio  : #8b5cf6;
    --amb  : #f59e0b;
    --ambl : #fcd34d;
    --grn  : #10b981;
    --red  : #ef4444;
    --rose : #fb7185;
    --t1   : #f0f6fc;
    --t2   : #8b9eb8;
    --t3   : #3d5370;
    --r    : 12px;
    --f    : 'Inter', system-ui, sans-serif;
}

*, *::before, *::after { box-sizing: border-box; }
html, body, .stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: var(--bg) !important;
    font-family: var(--f) !important;
}
*:not([data-testid="stIconMaterial"]):not([class*="material"]),
p, div, label, small, li { font-family: var(--f) !important; }
/* Restore Material Symbols font for Streamlit icons — our * rule above would break them */
[data-testid="stIconMaterial"],
[class*="material-symbols"],
[class*="material-icons"] {
    font-family: 'Material Symbols Rounded', 'Material Icons', sans-serif !important;
    font-variation-settings: 'FILL' 0, 'wght' 400, 'GRAD' 0, 'opsz' 24 !important;
    font-size: 1.1rem !important;
    line-height: 1 !important;
}
#MainMenu, footer, header,
[data-testid="collapsedControl"],
[data-testid="stDecoration"] { visibility: hidden !important; height: 0 !important; }
.block-container { padding: 0 !important; max-width: 100% !important; }

/* ── Navbar ── */
.navbar {
    display: flex; align-items: center; justify-content: space-between;
    padding: 15px 32px;
    background: rgba(5,13,26,.97);
    border-bottom: 1px solid var(--bdr);
    position: sticky; top: 0; z-index: 300;
}
.nb-brand {
    font-size: 1.65rem; font-weight: 800; letter-spacing: -.5px; line-height: 1;
    background: linear-gradient(100deg, var(--cyanl), var(--blue) 45%, var(--vio));
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.nb-sub {
    font-size: .63rem !important; font-weight: 500 !important;
    letter-spacing: 2.5px !important; text-transform: uppercase !important;
    color: var(--t3) !important; margin-top: 2px !important;
}
.pill {
    display: inline-flex; align-items: center; gap: 7px;
    padding: 6px 18px; border-radius: 99px;
    font-size: .76rem !important; font-weight: 700 !important;
}
.pill-on  { background: rgba(16,185,129,.1); color: #34d399 !important; border: 1px solid rgba(16,185,129,.4); }
.pill-off { background: rgba(239,68,68,.1);  color: var(--rose) !important; border: 1px solid rgba(239,68,68,.4); }

/* ── Metrics ── */
.mc {
    background: var(--bg2); border: 1px solid var(--bdr);
    border-radius: var(--r); padding: 12px 8px; text-align: center;
    transition: border-color .2s;
}
.mc:hover { border-color: var(--cyan); }
.mc-val {
    font-size: 1.5rem !important; font-weight: 800 !important; line-height: 1 !important;
    background: linear-gradient(135deg, var(--amb), var(--rose));
    -webkit-background-clip: text; -webkit-text-fill-color: transparent !important;
}
.mc-lbl {
    font-size: .58rem !important; font-weight: 700 !important;
    letter-spacing: 2px !important; text-transform: uppercase !important;
    color: var(--t3) !important; margin-top: 5px !important;
}

/* ── Section head ── */
.sh {
    font-size: .66rem !important; font-weight: 700 !important;
    letter-spacing: 2.5px !important; text-transform: uppercase !important;
    color: var(--cyan) !important; margin: 0 0 10px !important;
    display: flex; align-items: center; gap: 7px;
}

/* ── Divider ── */
.hr { height: 1px; margin: 14px 0;
      background: linear-gradient(90deg, transparent, var(--bdr), transparent); }

/* ── File uploader ── */
/* ── Hide file uploader label absolutely ── */
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] > div > label,
[data-testid="stFileUploader"] > div > div > label,
[data-testid="stFileUploader"] [data-testid="stWidgetLabel"],
[data-testid="stFileUploader"] [data-testid="stWidgetLabel"] p,
[data-testid="stFileUploader"] [data-testid="stWidgetLabel"] span,
[data-testid="stFileUploader"] [data-testid="stWidgetLabel"] div,
[data-testid="stFileUploader"] .st-emotion-cache-0 > label,
[data-testid="stFileUploader"] > div > [class*="label"] {
    position: absolute !important;
    width: 0 !important;
    height: 0 !important;
    overflow: hidden !important;
    clip: rect(0, 0, 0, 0) !important;
    white-space: nowrap !important;
    border: 0 !important;
    padding: 0 !important;
    margin: 0 !important;
    font-size: 0 !important;
    line-height: 0 !important;
    opacity: 0 !important;
    pointer-events: none !important;
    color: transparent !important;
    -webkit-text-fill-color: transparent !important;
}
[data-testid="stFileUploader"] section {
    background: var(--bg3) !important;
    border: 1.5px dashed rgba(6,182,212,.4) !important;
    border-radius: var(--r) !important;
}
[data-testid="stFileUploader"] section:hover { border-color: var(--cyan) !important; }
[data-testid="stFileUploader"] section span,
[data-testid="stFileUploader"] section small,
[data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stFileUploaderDropzoneInstructions"] small {
    color: var(--t3) !important; font-size: .8rem !important;
}
/* Browse-files button */
[data-testid="stFileUploader"] button,
[data-testid="stFileUploader"] button span,
[data-testid="stFileUploader"] button p,
[data-testid="baseButton-secondary"],
[data-testid="baseButton-secondary"] span,
button[data-testid="baseButton-secondary"] {
    background: linear-gradient(135deg, #0e3460, var(--blue)) !important;
    color: #ffffff !important;
    border: none !important; border-radius: 8px !important;
    font-weight: 600 !important; font-size: .82rem !important;
}
[data-testid="stFileUploader"] button:hover,
[data-testid="baseButton-secondary"]:hover {
    background: linear-gradient(135deg, var(--blue), var(--ind)) !important;
}

/* ── Progress bar ── */
.stProgress > div {
    background: rgba(255,255,255,.06) !important;
    border-radius: 99px !important; height: 7px !important; overflow: hidden !important;
}
.stProgress > div > div {
    background: linear-gradient(90deg, var(--cyan), var(--vio), var(--amb)) !important;
    border-radius: 99px !important; transition: width .4s ease !important;
}

/* ── Buttons ── */
.stButton > button {
    font-family: var(--f) !important; font-size: .88rem !important;
    font-weight: 600 !important; letter-spacing: .3px !important;
    color: #fff !important; border: none !important;
    border-radius: 9px !important; padding: 11px 20px !important;
    width: 100% !important; cursor: pointer !important;
    background: linear-gradient(135deg, #0e3460, var(--blue)) !important;
    box-shadow: 0 2px 10px rgba(59,130,246,.25) !important;
    transition: all .22s ease !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, var(--blue), var(--ind)) !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(99,102,241,.4) !important;
}
div[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(135deg, #92400e, var(--amb)) !important;
    color: #0c1218 !important; font-size: .95rem !important;
    font-weight: 700 !important; border-radius: 9px !important;
    padding: 11px 20px !important; width: 100% !important;
    border: none !important; box-shadow: 0 2px 12px rgba(245,158,11,.35) !important;
    transition: all .22s !important;
}
div[data-testid="stFormSubmitButton"] > button:hover {
    background: linear-gradient(135deg, var(--amb), var(--ambl)) !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 22px rgba(245,158,11,.5) !important;
}

/* ── Text input (belt+braces over dark theme) ── */
.stTextInput > div > div,
.stTextInput > div > div > input,
[data-baseweb="input"],
[data-baseweb="base-input"],
[data-baseweb="base-input"] > input {
    background: var(--bg3) !important; background-color: var(--bg3) !important;
    color: var(--t1) !important; font-size: 1rem !important;
    border-color: var(--bdr) !important; border-radius: 10px !important;
    caret-color: var(--cyan) !important;
}
.stTextInput > div > div > input:focus { border-color: var(--cyan) !important; box-shadow: 0 0 0 3px rgba(6,182,212,.2) !important; }
.stTextInput > div > div > input::placeholder { color: var(--t3) !important; font-style: italic; }
.stTextInput label, [data-testid="stWidgetLabel"] { display: none !important; }

/* ── Chat messages ── */
.mu {
    background: linear-gradient(135deg, #0e2a52, #1a40a0);
    border-radius: 20px 20px 5px 20px;
    padding: 15px 20px; margin: 12px 0; margin-left: 10%;
    box-shadow: 0 4px 22px rgba(26,64,160,.3); line-height: 1.7;
}
.mu *, .mu p { color: #dbeafe !important; font-size: 1rem !important; }
.ma {
    background: var(--bg2); border-radius: 20px 20px 20px 5px;
    border-left: 3px solid var(--amb);
    padding: 15px 20px; margin: 12px 0; margin-right: 10%;
    box-shadow: 0 4px 20px rgba(0,0,0,.3); line-height: 1.7;
}
.ma *, .ma p { color: #cbd5e1 !important; font-size: 1rem !important; }
.mr {
    font-size: .63rem !important; font-weight: 700 !important;
    letter-spacing: 2px !important; text-transform: uppercase !important;
    margin-bottom: 8px !important; display: block !important; opacity: .7;
}

/* ── Source card ── */
.sc {
    background: rgba(5,13,26,.7); border: 1px solid var(--bdr);
    border-radius: 10px; padding: 12px 16px; margin: 7px 0; line-height: 1.65;
}
.sc * { font-size: .82rem !important; }
.sc-n { color: var(--cyan) !important; font-weight: 700 !important; }
.sc-f { color: var(--amb) !important; }
.sc-p { color: var(--t3) !important; }
.sc-tx{ color: #475569 !important; }

/* ── Onboarding ── */
.ob { text-align: center; padding: 60px 24px; }
.ob-ic { font-size: 4rem; display: block; line-height: 1; }
.ob-t { font-size: 1.15rem !important; font-weight: 700 !important; color: var(--t2) !important; margin-top: 18px !important; }
.ob-d { font-size: .9rem !important; color: var(--t3) !important; margin-top: 10px !important; line-height: 1.75 !important; }

/* ── File chip ── */
.fc {
    display: flex; align-items: center; gap: 9px;
    background: var(--bg3); border: 1px solid var(--bdr);
    border-radius: 9px; padding: 9px 13px; margin-bottom: 8px;
    font-size: .84rem !important; word-break: break-all;
}
.fd { width: 8px; height: 8px; border-radius: 50%; background: var(--grn); flex-shrink: 0; }

/* ── Config row (normal) ── */
.cr { display: flex; justify-content: space-between; padding: 7px 0; border-bottom: 1px solid rgba(255,255,255,.04); }
.ck { font-size: .82rem !important; color: var(--t3) !important; }
.cv { font-size: .82rem !important; color: var(--t2) !important; font-weight: 500 !important; }

/* ── Config row compact (no expander) ── */
.cfg-sm {
    display: flex; justify-content: space-between; align-items: center;
    padding: 3px 2px; border-bottom: 1px solid rgba(255,255,255,.04);
}
.cfg-k { font-size: .68rem !important; color: var(--t3) !important; white-space: nowrap; }
.cfg-v { font-size: .68rem !important; color: var(--t2) !important; font-weight: 500 !important; text-align: right; }

/* ── Progress label ── */
.pl { font-size: .84rem !important; color: var(--t2) !important; margin-bottom: 5px !important; font-weight: 500 !important; display: flex; align-items: center; gap: 7px; }

/* ── Expander ── */
[data-testid="stExpander"] {
    background: var(--bg2) !important; border: 1px solid var(--bdr) !important;
    border-radius: var(--r) !important; overflow: hidden !important;
    margin-bottom: 6px !important;
}
[data-testid="stExpander"] summary {
    padding: 10px 14px !important;
    background: var(--bg3) !important;
}
[data-testid="stExpander"] summary span,
[data-testid="stExpander"] summary p {
    color: #67e8f9 !important;
    font-size: .84rem !important;
    font-weight: 600 !important;
    -webkit-text-fill-color: #67e8f9 !important;
    background: none !important;
}
/* Hide broken "arrow_fl" icon text, show a clean CSS arrow instead */
[data-testid="stExpanderToggleIcon"] {
    font-size: 0 !important;
    width: 16px !important; height: 16px !important;
    opacity: .6 !important;
}

/* ── Alerts ── */
[data-testid="stAlert"] { border-radius: 10px !important; font-size: .88rem !important; }
[data-testid="stAlert"] p, [data-testid="stAlert"] span { color: inherit !important; font-size: .88rem !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--bdr); border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: var(--cyan); }

/* ── Footer ── */
.footer {
    position: fixed; bottom: 0; left: 0; right: 0; z-index: 9999;
    background: linear-gradient(90deg, #030d1a, #06152a, #030d1a);
    border-top: 1px solid var(--bdr);
    padding: 8px 24px;
    display: flex; align-items: center; justify-content: center;
    flex-wrap: wrap; gap: 8px;
}
.fb  { font-size: .82rem !important; font-weight: 800 !important;
       background: linear-gradient(90deg, var(--cyanl), var(--vio));
       -webkit-background-clip: text; -webkit-text-fill-color: transparent !important; }
.fs  { color: var(--bdr) !important; font-size: .75rem !important; }
.ft  { color: var(--t3) !important; font-size: .76rem !important; }
.fn  { font-size: .8rem !important; font-weight: 800 !important; color: var(--ambl) !important; }
.fph { font-size: .8rem !important; font-weight: 700 !important; color: #c084fc !important; }
.fp  { font-size: .72rem !important; font-style: italic !important; color: var(--t3) !important; }
.foot-space { height: 48px; }

@media (max-width: 900px) {
    .navbar { padding: 12px 16px; }
    .nb-brand { font-size: 1.25rem !important; }
    .mu { margin-left: 0 !important; }
    .ma { margin-right: 0 !important; }
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ──────────────────────────────────────────────────────────────────
CHROMA_DIR = "chroma_db"

def db_is_ready():
    return os.path.isdir(CHROMA_DIR) and os.path.isfile(os.path.join(CHROMA_DIR, "chroma.sqlite3"))

def clear_database():
    if os.path.isdir(CHROMA_DIR): shutil.rmtree(CHROMA_DIR)

def process_pdf(file, embedding_model):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file.getvalue()); tmp_path = tmp.name
    try:
        raw = PyPDFLoader(tmp_path).load()
        if not raw: raise ValueError("No text could be extracted from this PDF.")
        chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(raw)
        Chroma.from_documents(documents=chunks, embedding=embedding_model, persist_directory=CHROMA_DIR)
        return len(raw), len(chunks)
    finally:
        os.unlink(tmp_path)

def rag_query(query, embedding_model, llm):
    vs   = Chroma(persist_directory=CHROMA_DIR, embedding_function=embedding_model)
    docs = vs.as_retriever(search_type="mmr",
                           search_kwargs={"k":4,"fetch_k":10,"lambda_mult":0.5}).invoke(query)
    ctx  = "\n\n".join(d.page_content for d in docs)
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful AI assistant.\n\nUse ONLY the provided context.\n\n"
         'If not in context say: "I could not find the answer in the document."'),
        ("human", "Context:\n{context}\n\nQuestion:\n{question}"),
    ])
    return llm.invoke(prompt.invoke({"context": ctx, "question": query})).content, docs


# ── Cached resources ──────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_embedding_model(): return MistralAIEmbeddings()

@st.cache_resource(show_spinner=False)
def load_llm(): return ChatMistralAI(model="mistral-small-2506")


# ── Session state ─────────────────────────────────────────────────────────────
for k, v in {"messages":[],"indexed_files":[],"total_pages":0,
             "total_chunks":0,"confirm_clear":False,"pending_query":""}.items():
    if k not in st.session_state: st.session_state[k] = v


# ── Load models ───────────────────────────────────────────────────────────────
with st.spinner("⚡ Initialising AI engine…"):
    emb = load_embedding_model()
    llm = load_llm()


# ── Process pending query ─────────────────────────────────────────────────────
if st.session_state.pending_query:
    q = st.session_state.pending_query
    st.session_state.pending_query = ""
    if db_is_ready():
        with st.spinner("🧠 Searching knowledge base…"):
            try:
                ans, srcs = rag_query(q, emb, llm)
                st.session_state.messages.append({"role":"assistant","content":ans,"sources":srcs})
            except Exception as e:
                st.session_state.messages.append({"role":"assistant","content":f"⚠️ Error: {e}","sources":[]})


# ── Navbar ────────────────────────────────────────────────────────────────────
ready    = db_is_ready()
pill_cls = "pill-on" if ready else "pill-off"
pill_txt = "● Vector DB Ready" if ready else "● No Documents Loaded"

st.markdown(f"""
<div class="navbar">
  <div>
    <div class="nb-brand">🧠 MenkarAI</div>
    <div class="nb-sub">Document Intelligence Platform</div>
  </div>
  <span class="pill {pill_cls}">{pill_txt}</span>
</div>""", unsafe_allow_html=True)
st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)


# ── Layout ────────────────────────────────────────────────────────────────────
LEFT, RIGHT = st.columns([1, 2.6], gap="large")

# ════════════════════════ LEFT PANEL ════════════════════════════════════════
with LEFT:
    st.markdown("<div style='padding:0 4px;'>", unsafe_allow_html=True)

    # Metrics
    n_q = len([m for m in st.session_state.messages if m["role"] == "user"])
    dbi = "🟢" if ready else "🔴"
    a,b = st.columns(2)
    a.markdown(f'<div class="mc"><div class="mc-val">{n_q}</div><div class="mc-lbl">Queries</div></div>', unsafe_allow_html=True)
    b.markdown(f'<div class="mc"><div class="mc-val">{len(st.session_state.indexed_files)}</div><div class="mc-lbl">Docs</div></div>', unsafe_allow_html=True)
    c,d = st.columns(2)
    c.markdown(f'<div class="mc"><div class="mc-val">{st.session_state.total_chunks}</div><div class="mc-lbl">Chunks</div></div>', unsafe_allow_html=True)
    d.markdown(f'<div class="mc"><div class="mc-val">{dbi}</div><div class="mc-lbl">DB</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="hr"></div>', unsafe_allow_html=True)

    # Upload
    st.markdown('<div class="sh">📄 Upload PDF Document</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("\u200b", type=["pdf"],
                                help="Upload PDF to knowledge base",
                                label_visibility="collapsed")

    if uploaded:
        mb = len(uploaded.getvalue()) / 1_048_576
        st.markdown(f"""
        <div style="display:flex;align-items:flex-start;gap:10px;padding:10px 2px 6px;">
          <span style="font-size:1.4rem">📎</span>
          <div>
            <div style="color:#f0f6fc!important;font-size:.9rem;font-weight:600;word-break:break-all;">{uploaded.name}</div>
            <div style="color:#3d5370!important;font-size:.75rem;margin-top:2px;">{mb:.2f} MB · PDF</div>
          </div>
        </div>""", unsafe_allow_html=True)

        if uploaded.name in st.session_state.indexed_files:
            st.success("✅ Already indexed in this session")
        else:
            if st.button("⚡  Process & Index Document", use_container_width=True, key="btn_proc"):
                prog = st.progress(0); lbl = st.empty()
                for pct, ico, msg in [(12,"📖","Loading PDF pages…"),(38,"✂️","Splitting into chunks…"),
                                       (68,"🔮","Generating embeddings…"),(90,"💾","Saving to vector store…")]:
                    lbl.markdown(f'<div class="pl">{ico} {msg}</div>', unsafe_allow_html=True)
                    prog.progress(pct); time.sleep(0.22)
                try:
                    pages, chunks = process_pdf(uploaded, emb)
                    prog.progress(100)
                    lbl.markdown('<div class="pl" style="color:#34d399!important;">✅ <span style="color:#34d399!important;">Indexing complete!</span></div>', unsafe_allow_html=True)
                    st.session_state.indexed_files.append(uploaded.name)
                    st.session_state.total_pages  += pages
                    st.session_state.total_chunks += chunks
                    st.success(f"**{pages}** pages · **{chunks}** chunks indexed")
                    time.sleep(1.1); st.rerun()
                except Exception as e:
                    prog.empty(); lbl.empty(); st.error(f"❌ {e}")

    st.markdown('<div class="hr"></div>', unsafe_allow_html=True)

    # Actions
    st.markdown('<div class="sh">⚡ Actions</div>', unsafe_allow_html=True)
    if st.button("🗑️  Clear Chat History", use_container_width=True, key="btn_cc"):
        st.session_state.messages = []; st.rerun()

    if not st.session_state.confirm_clear:
        if st.button("🔥  Clear Vector Database", use_container_width=True, key="btn_cdb"):
            st.session_state.confirm_clear = True; st.rerun()
    else:
        st.warning("⚠️ **Permanently deletes all indexed documents.** Confirm?")
        ya, na = st.columns(2)
        with ya:
            if st.button("✅ Yes, Delete", use_container_width=True, key="btn_y"):
                clear_database()
                st.session_state.update({"indexed_files":[],"total_pages":0,
                                         "total_chunks":0,"messages":[],"confirm_clear":False})
                st.success("✅ Database cleared."); time.sleep(0.8); st.rerun()
        with na:
            if st.button("❌ Cancel", use_container_width=True, key="btn_n"):
                st.session_state.confirm_clear = False; st.rerun()

    st.markdown('<div class="hr"></div>', unsafe_allow_html=True)

    # Indexed files
    st.markdown('<div class="hr"></div>', unsafe_allow_html=True)
    st.markdown('<div class="sh">📚 Indexed Documents</div>', unsafe_allow_html=True)
    if st.session_state.indexed_files:
        for f in st.session_state.indexed_files:
            st.markdown(
                f'<div class="fc"><div class="fd"></div>'
                f'<span style="color:#8b9eb8!important;font-size:.82rem;">{f}</span></div>',
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            '<div style="color:#3d5370!important;font-size:.82rem;padding:4px 2px;">'
            'No documents indexed yet.</div>',
            unsafe_allow_html=True,
        )

    # Config — inline, compact font, no expander
    st.markdown('<div class="hr"></div>', unsafe_allow_html=True)
    st.markdown('<div class="sh">⚙️ Configuration</div>', unsafe_allow_html=True)
    for k, v in {
        "🤖 LLM":        "Mistral Small 2506",
        "🔮 Embeddings": "MistralAI · 1024-dim",
        "🗄️ Vector DB":  "ChromaDB",
        "🔍 Retrieval":  "MMR · k=4 · λ=0.5",
        "✂️ Chunk":       "1000 / overlap 200",
    }.items():
        st.markdown(
            f'<div class="cfg-sm">'
            f'<span class="cfg-k">{k}</span>'
            f'<span class="cfg-v">{v}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)


# ════════════════════════ RIGHT PANEL ═══════════════════════════════════════
with RIGHT:
    st.markdown('<div class="sh">💬 AI Chat</div>', unsafe_allow_html=True)

    if not ready and not st.session_state.messages:
        st.markdown("""
        <div class="ob">
          <span class="ob-ic">📂</span>
          <div class="ob-t">Knowledge Base is Empty</div>
          <div class="ob-d">Upload a PDF using the <strong style="color:#67e8f9!important;">left panel</strong>,
          then click <strong style="color:#fcd34d!important;">⚡ Process &amp; Index Document</strong>.</div>
        </div>""", unsafe_allow_html=True)
    elif ready and not st.session_state.messages:
        st.markdown("""
        <div class="ob">
          <span class="ob-ic">✅</span>
          <div class="ob-t">Knowledge Base Ready</div>
          <div class="ob-d">Documents indexed. Type your question below and press
          <strong style="color:#fcd34d!important;">Send</strong>.</div>
        </div>""", unsafe_allow_html=True)

    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(f'<div class="mu"><span class="mr" style="color:#93c5fd!important;">👤 You</span>{msg["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="ma"><span class="mr" style="color:#fbbf24!important;">🧠 MenkarAI</span>{msg["content"]}</div>', unsafe_allow_html=True)
            if msg.get("sources"):
                with st.expander(f"📎 Source References  ({len(msg['sources'])} chunks)", expanded=False):
                    for i, doc in enumerate(msg["sources"]):
                        src  = os.path.basename(str(doc.metadata.get("source","Unknown")))
                        page = doc.metadata.get("page","–")
                        st.markdown(f"""
                        <div class="sc">
                          <span class="sc-n">Chunk {i+1}</span> &nbsp;·&nbsp;
                          <span class="sc-f">📄 {src}</span> &nbsp;·&nbsp;
                          <span class="sc-p">Page {page}</span><br>
                          <span class="sc-tx">{doc.page_content[:260]}…</span>
                        </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

    with st.form("chat_form", clear_on_submit=True):
        ic, bc = st.columns([5, 1])
        with ic:
            user_q = st.text_input("q", placeholder="Ask anything about your uploaded documents…", label_visibility="collapsed")
        with bc:
            sent = st.form_submit_button("Send ➤", use_container_width=True)

    if sent and user_q and user_q.strip():
        q = user_q.strip()
        if not db_is_ready():
            st.warning("⚠️ No documents indexed. Upload a PDF first.")
        else:
            st.session_state.messages.append({"role":"user","content":q})
            st.session_state.pending_query = q
            st.rerun()

    st.markdown('<div class="foot-space"></div>', unsafe_allow_html=True)


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
  <span class="fb">🧠 MenkarAI</span>
  <span class="fs">·</span><span class="ft">Document Intelligence Platform</span>
  <span class="fs">·</span><span class="ft">Author:</span>
  <span class="fn">Swapnil Menkar</span>
  <span class="fs">–</span><span class="fph">8149005578</span>
  <span class="fs">·</span><span class="fp">Powered by Mistral AI &amp; ChromaDB</span>
</div>
""", unsafe_allow_html=True)
