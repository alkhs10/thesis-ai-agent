import os
import datetime
import uuid
import streamlit as st
import google.generativeai as genai

from langchain_ollama import OllamaEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

from dotenv import load_dotenv
load_dotenv()

from auth import register_user, login_user, send_password_reset, get_profile, save_profile, build_user_context, save_chat, get_user_chats, get_chat, delete_chat

EMBEDDING_MODEL = "bge-m3"
COLLECTION_NAME = "ds_unipi"
QDRANT_PATH     = "./qdrant_db"


DIRECTIONS = [
    "Κορμός (1ο-4ο εξ.)",
    "ΣΛΔ (Συστήματα Λογισμικού & Δεδομένων)",
    "Τ&Δ (Τηλεπικοινωνίες & Δίκτυα)",
    "ΥΥΥ (Υπολογιστικές Υποδομές & Υπηρεσίες)"
]
YEARS = list(range(2015, 2026))

st.set_page_config(
    page_title="DS UniPi AI Assistant",
    page_icon="🎓",
    layout="wide",
)

st.markdown("""
<style>
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(12px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes fadeIn {
    from { opacity: 0; }
    to   { opacity: 1; }
}

div[data-testid="InputInstructions"] {
    display: none !important;
}

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    font-size: 18px;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1e3a5f 0%, #2c5282 40%, #3b6da8 100%);
    border-right: 1px solid rgba(255,255,255,0.08);
}
section[data-testid="stSidebar"] * {
    color: #ffffff !important;
}
section[data-testid="stSidebar"] h2 {
    font-size: 0.85rem !important;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    opacity: 1 !important;
    color: #ffffff !important;
    margin-top: 0.5rem !important;
}
/* caption text (name, year, direction) */
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
section[data-testid="stSidebar"] small,
section[data-testid="stSidebar"] .stMarkdown p {
    color: #ffffff !important;
    opacity: 1 !important;
    font-size: 0.9rem !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
    background-color: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.25);
    color: #ffffff !important;
    border-radius: 8px;
    transition: all 0.25s ease;
    font-size: 0.85rem;
}
section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
    background-color: rgba(255,255,255,0.22);
    border-color: rgba(255,255,255,0.4);
    transform: translateX(2px);
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #4a9eff, #2b7de9);
    border: none;
    border-radius: 8px;
    transition: all 0.25s ease;
    color: #ffffff !important;
    font-weight: 600 !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #3a8eef, #1b6dd9);
    box-shadow: 0 4px 16px rgba(42, 125, 233, 0.4);
    transform: translateY(-1px);
}
section[data-testid="stSidebar"] hr {
    border-top: 1px solid rgba(255,255,255,0.15) !important;
}

/* --- DARK TEXT on white-background inputs/selects (must come AFTER the * rule) --- */
section[data-testid="stSidebar"] input {
    color: #1e293b !important;
    background-color: #ffffff !important;
}
section[data-testid="stSidebar"] input::placeholder {
    color: #64748b !important;
    opacity: 1 !important;
}
/* All elements inside a baseweb select get dark text */
section[data-testid="stSidebar"] [data-baseweb="select"] *,
section[data-testid="stSidebar"] [data-baseweb="select"] div,
section[data-testid="stSidebar"] [data-baseweb="select"] span,
section[data-testid="stSidebar"] [data-baseweb="select"] p,
section[data-testid="stSidebar"] [data-baseweb="select"] input {
    color: #1e293b !important;
    background-color: #ffffff !important;
}
/* Expander header stays white text */
section[data-testid="stSidebar"] .streamlit-expanderHeader,
section[data-testid="stSidebar"] [data-testid="stExpander"] summary {
    background-color: rgba(255,255,255,0.15) !important;
    border-radius: 8px !important;
    border: 1px solid rgba(255,255,255,0.3) !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    padding: 0.5rem 0.75rem !important;
}
section[data-testid="stSidebar"] .streamlit-expanderHeader *,
section[data-testid="stSidebar"] [data-testid="stExpander"] summary * {
    color: #ffffff !important;
    background-color: transparent !important;
}
section[data-testid="stSidebar"] .streamlit-expanderHeader:hover,
section[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover {
    background-color: rgba(255,255,255,0.25) !important;
}
/* Labels white */
section[data-testid="stSidebar"] label {
    color: #ffffff !important;
    font-weight: 500 !important;
    opacity: 1 !important;
}
/* st.info box inside sidebar */
section[data-testid="stSidebar"] [data-testid="stNotification"],
section[data-testid="stSidebar"] .stAlert {
    background-color: rgba(255,255,255,0.15) !important;
    border: 1px solid rgba(255,255,255,0.3) !important;
    border-radius: 8px !important;
}
section[data-testid="stSidebar"] [data-testid="stNotification"] *,
section[data-testid="stSidebar"] .stAlert *,
section[data-testid="stSidebar"] [data-baseweb="notification"] * {
    color: #ffffff !important;
}



[data-testid="stChatMessage"] {
    border-radius: 14px;
    padding: 1.1rem 1.3rem;
    margin-bottom: 0.6rem;
    animation: fadeInUp 0.4s ease-out;
    box-shadow: 0 1px 4px rgba(0,0,0,0.04);
    border: 1px solid rgba(0,0,0,0.04);
}

/* --- Chat Input Fix --- */
[data-testid="stBottom"] {
    background: transparent !important;
    box-shadow: none !important;
    border: none !important;
    padding-bottom: 0 !important;
}
[data-testid="stBottom"] > div {
    background: transparent !important;
    box-shadow: none !important;
    border: none !important;
    padding-bottom: 0 !important;
}
[data-testid="stChatInput"] {
    animation: fadeIn 0.5s ease-out;
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
}
[data-testid="stChatInput"] > div {
    display: flex !important;
    align-items: center !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    gap: 0 !important;
}
[data-testid="stChatInput"] textarea {
    border-radius: 14px !important;
    border: 1.5px solid rgba(59, 130, 246, 0.2) !important;
    padding: 0.75rem 3.5rem 0.75rem 1.1rem !important;
    margin: 0 !important;
    transition: border-color 0.3s ease, box-shadow 0.3s ease;
    resize: none !important;
    line-height: 1.5 !important;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: rgba(59, 130, 246, 0.5) !important;
    box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.1) !important;
    outline: none !important;
}
[data-testid="stChatInput"] button {
    position: absolute !important;
    right: 0.75rem !important;
    top: 50% !important;
    bottom: unset !important;
    transform: translateY(-50%) !important;
    margin: 0 !important;
    padding: 0.4rem !important;
    border-radius: 8px !important;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #3b82f6, #2563eb);
    border: none;
    border-radius: 10px;
    font-weight: 500;
    letter-spacing: 0.3px;
    transition: all 0.3s ease;
    box-shadow: 0 2px 8px rgba(37, 99, 235, 0.2);
}
.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #2563eb, #1d4ed8);
    box-shadow: 0 6px 20px rgba(37, 99, 235, 0.35);
    transform: translateY(-1px);
}
.stButton > button[kind="primary"]:active {
    transform: translateY(0);
}

.stButton > button[kind="secondary"] {
    border-radius: 10px;
    transition: all 0.25s ease;
}
.stButton > button[kind="secondary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
}

.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    border-bottom: 2px solid rgba(0,0,0,0.06);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px 8px 0 0;
    font-weight: 500;
    transition: all 0.2s ease;
}

.stTextInput > div > div > input {
    border-radius: 10px;
    transition: border-color 0.3s ease, box-shadow 0.3s ease;
}
.stTextInput > div > div > input:focus {
    border-color: #3b82f6;
    box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.1);
}

.streamlit-expanderHeader {
    font-weight: 500;
    border-radius: 10px;
}

hr {
    border: none;
    border-top: 1px solid rgba(0,0,0,0.06);
    margin: 1rem 0;
}

h1 {
    font-weight: 700 !important;
    letter-spacing: -0.5px !important;
    animation: fadeIn 0.6s ease-out;
}

.main .block-container {
    animation: fadeIn 0.5s ease-out;
}

[data-baseweb="select"] > div {
    border-radius: 10px !important;
}

.stAlert {
    border-radius: 10px;
    animation: fadeIn 0.4s ease-out;
}
</style>
""", unsafe_allow_html=True)

# αρχικές τιμές για το session state
for key, default in [
    ("logged_in",   False),
    ("user",        None),
    ("profile",     None),
    ("current_chat_id", None),
    ("current_chat_title", None),
    ("messages",    []),
    ("auth_tab",    "login"),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# σελίδα σύνδεσης εγγραφής
def page_auth():
    st.title("DS UniPi — Ψηφιακός Βοηθός")
    st.caption("Τμήμα Ψηφιακών Συστημάτων · Πανεπιστήμιο Πειραιώς")
    st.markdown("---")

    tab_login, tab_register = st.tabs(["Σύνδεση", "Εγγραφή"])

    with tab_login:
        st.subheader("Σύνδεση")
        email    = st.text_input("Email", key="li_email")
        password = st.text_input("Κωδικός", type="password", key="li_pass")

        if st.button("Σύνδεση", use_container_width=True, type="primary"):
            if not email or not password:
                st.warning("Συμπλήρωσε email και κωδικό.")
            else:
                result = login_user(email, password)
                if result["ok"]:
                    user    = result["user"]
                    uid     = user["localId"]
                    profile = get_profile(uid)
                    st.session_state.logged_in = True
                    st.session_state.user      = user
                    st.session_state.profile   = profile
                    st.rerun()
                else:
                    st.error(f"Σφάλμα: {result['error']}")

        col1, _ = st.columns([0.35, 0.65])
        with col1:
            with st.expander("Ξέχασες τον κωδικό σου;"):
                reset_email = st.text_input("Email λογαριασμού", key="reset_email")
                if st.button("Αποστολή email", use_container_width=True):
                    if not reset_email:
                        st.warning("Συμπλήρωσε το email σου.")
                    else:
                        with st.spinner("Αποστολή..."):
                            res = send_password_reset(reset_email)
                        if res["ok"]:
                            st.success(f"Εστάλη στο {reset_email}")
                        else:
                            st.error(f"Σφάλμα: {res['error']}")

    with tab_register:
        st.subheader("Δημιουργία λογαριασμού")
        r_name  = st.text_input("Ονοματεπώνυμο", key="reg_name")
        r_email = st.text_input("Email", key="reg_email")
        r_pass  = st.text_input("Κωδικός (min 6 χαρ.)", type="password", key="reg_pass")
        r_year  = st.selectbox("Έτος εισαγωγής", YEARS, index=len(YEARS)-2, key="reg_year")

        now = datetime.datetime.now()
        years_diff = now.year - r_year
        if now.month >= 9:
            years_diff += 1

        if years_diff < 3:
            st.info("Βρίσκεσαι στον Κορμό (1ο-4ο εξάμηνο), οπότε δεν έχεις επιλέξει ακόμα κατεύθυνση.")
            r_dir = DIRECTIONS[0]
        else:
            r_dir = st.selectbox("Κατεύθυνση", DIRECTIONS[1:], key="reg_dir")

        if st.button("Εγγραφή", use_container_width=True, type="primary"):
            if not all([r_name, r_email, r_pass]):
                st.warning("Συμπλήρωσε όλα τα πεδία.")
            else:
                with st.spinner("Δημιουργία λογαριασμού..."):
                    result = register_user(r_email, r_pass)
                if result["ok"]:
                    user    = result["user"]
                    uid     = user["localId"]
                    profile = {
                        "name":      r_name,
                        "year":      r_year,
                        "direction": r_dir,
                        "email":     r_email,
                    }
                    save_profile(uid, profile)
                    st.session_state.logged_in = True
                    st.session_state.user      = user
                    st.session_state.profile   = profile
                    st.success("Επιτυχής εγγραφή! Καλωσήρθες.")
                    st.rerun()
                else:
                    st.error(f"Σφάλμα: {result['error']}")


# ρύθμιση προφίλ για νέους χρήστες
def page_profile_setup():
    st.title("Συμπλήρωσε το προφίλ σου")
    st.info("Χρειαζόμαστε μερικά στοιχεία για να εξατομικεύσουμε τις απαντήσεις.")

    name = st.text_input("Ονοματεπώνυμο")
    year = st.selectbox("Έτος εισαγωγής", YEARS, index=len(YEARS)-2)

    now = datetime.datetime.now()
    years_diff = now.year - year
    if now.month >= 9:
        years_diff += 1

    if years_diff < 3:
        st.info("Βρίσκεσαι στον Κορμό (1ο-4ο εξάμηνο), οπότε δεν έχεις επιλέξει ακόμα κατεύθυνση.")
        direc = DIRECTIONS[0]
    else:
        direc = st.selectbox("Κατεύθυνση", DIRECTIONS[1:])

    if st.button("Αποθήκευση", type="primary"):
        if not name:
            st.warning("Βάλε το όνομά σου.")
        else:
            uid     = st.session_state.user["localId"]
            profile = {"name": name, "year": year, "direction": direc}
            save_profile(uid, profile)
            st.session_state.profile = profile
            st.rerun()


# φόρτωση της τοπικής vector βάσης
def load_db():
    if not os.path.exists(QDRANT_PATH):
        return None
    try:
        client   = QdrantClient(path=QDRANT_PATH)
        existing = [c.name for c in client.get_collections().collections]
        if COLLECTION_NAME not in existing:
            client.close()
            return None
        embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
        return QdrantVectorStore(
            client          = client,
            collection_name = COLLECTION_NAME,
            embedding       = embeddings,
        )
    except Exception:
        return None


def format_docs(docs):
    sections = []
    for d in docs:
        sections.append(
            f"ΤΥΠΟΣ: {d.metadata.get('type', 'unknown')}\n"
            f"ΠΗΓΗ: {d.metadata.get('source', 'unknown')}\n"
            f"ΚΕΙΜΕΝΟ:\n{d.page_content}"
        )
    return "\n\n---\n\n".join(sections)


# αυτόματος τίτλος για κάθε συνομιλία
def generate_chat_title(question: str, chat_model: str) -> str:
    try:
        llm = ChatGoogleGenerativeAI(model=chat_model, temperature=0.1)
        prompt = ChatPromptTemplate.from_template(
            "Δώσε έναν πολύ σύντομο τίτλο (2 μέχρι 5 λέξεις το πολύ) που να συνοψίζει το νόημα της ακόλουθης φράσης. "
            "Μην βάλεις τελείες, εισαγωγικά, ή εξηγήσεις. Απευθείας τον τίτλο.\n\n"
            "Φράση: {question}"
        )
        chain = prompt | llm | StrOutputParser()
        result = chain.invoke({"question": question})
        return result.strip(' ".\n')[:40]
    except Exception as e:
        words = question.split()
        return " ".join(words[:4]) + ("..." if len(words) > 4 else "")


# αναζήτηση στη βάση και δημιουργία απάντησης
def get_response(question: str, db, chat_model: str, user_context: str) -> str:
    retriever = db.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 8, "fetch_k": 60},
    )
    docs = retriever.invoke(question)

    schedule_keywords = ["ώρα", "πρόγραμμα", "διδασκαλία", "αίθουσα", "πότε", "μέρα",
                         "δευτέρα", "τρίτη", "τετάρτη", "πέμπτη", "παρασκευή",
                         "εξάμηνο", "μάθημα", "διδάσκεται", "schedule",
                         "καθηγητ", "διδάσκων", "πότε διδάσκεται", "ποια μέρα",
                         "τι ώρα", "ποιο εξάμηνο", "αίθουσα", "ωρολόγιο"]
    direction_keywords = ["κατεύθυνση", "επιλεγόμενα", "επιλογή", "υποχρεωτικά", "μαθήματα",
                          "τ&δ", "τηλεπικοινωνί", "δίκτυ", "κατ/νση", "ypk", "ydk", "κορμό"]
    q_lower = question.lower()

    def _filtered_search(type_value: str, k: int = 4):
        try:
            f = Filter(must=[FieldCondition(key="metadata.type", match=MatchValue(value=type_value))])
            return db.similarity_search(question, k=k, filter=f)
        except Exception:
            return []

    def _merge(base, extra):
        seen = {id(d) for d in base}
        for d in extra:
            if id(d) not in seen:
                base.append(d)

    if any(kw in q_lower for kw in schedule_keywords):
        _merge(docs, _filtered_search("curriculum", k=27))

    if any(kw in q_lower for kw in direction_keywords):
        _merge(docs, _filtered_search("direction_info", k=5))

    if not docs or sum(len(d.page_content) for d in docs) < 300:
        return (
            "Δεν βρήκα αρκετές πληροφορίες στη βάση για την ερώτησή σου. "
            "Δοκίμασε να επισκεφτείς το https://www.ds.unipi.gr/ "
            "ή επικοινώνησε με τη Γραμματεία."
        )

    llm = ChatGoogleGenerativeAI(model=chat_model, temperature=0.3)

    template = f"""
ΡΟΛΟΣ:
Είσαι ψηφιακός βοηθός του Τμήματος Ψηφιακών Συστημάτων του Πανεπιστημίου Πειραιώς.

{user_context}

ΚΑΝΟΝΕΣ ΑΠΑΝΤΗΣΗΣ:
1. Απάντα με βάση ΜΟΝΟ το παρεχόμενο context.
2. Αν η πληροφορία δεν υπάρχει, πρότεινε πού μπορεί να βρεθεί.
3. Λάβε υπόψη το έτος και κατεύθυνση του χρήστη όταν απαντάς για μαθήματα/εξεταστικές.
4. Να είσαι εξυπηρετικός, ανθρώπινος, ποτέ μονολεκτικός.
5. Αν υπάρχει σύνδεσμος/πηγή, ανέφερέ τον.

CONTEXT:
{{context}}

ΕΡΩΤΗΣΗ:
{{question}}
"""

    prompt = ChatPromptTemplate.from_template(template)
    chain = (
        {
            "context":  RunnablePassthrough() | (lambda _: format_docs(docs)),
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain.invoke(question)


# κύρια σελίδα
def page_chat():
    profile      = st.session_state.profile or {}
    user_context = build_user_context(profile) if profile else ""
    name         = profile.get("name", "Φοιτητής")

    with st.sidebar:
        st.header("Προφίλ")
        if profile:
            st.caption(f"{name}")
            st.caption(
                f"Εισαγωγή: {profile.get('year', '—')}  "
                f"Κατεύθυνση: {profile.get('direction', '—')}"
            )

        with st.expander("Επεξεργασία Προφίλ"):
            new_name = st.text_input("Όνομα", value=profile.get("name", ""), key="edit_name")
            new_year = st.selectbox("Έτος", YEARS,
                                    index=YEARS.index(profile.get("year", YEARS[-2]))
                                    if profile.get("year") in YEARS else len(YEARS)-2,
                                    key="edit_year")

            now = datetime.datetime.now()
            years_diff = now.year - new_year
            if now.month >= 9:
                years_diff += 1

            if years_diff < 3:
                st.info("Στον Κορμό δεν επιλέγεται κατεύθυνση.")
                new_dir = DIRECTIONS[0]
            else:
                new_dir = st.selectbox("Κατεύθυνση", DIRECTIONS[1:],
                                       index=DIRECTIONS[1:].index(profile.get("direction", DIRECTIONS[1]))
                                       if profile.get("direction") in DIRECTIONS[1:] else 0,
                                       key="edit_dir")

            if st.button("Αποθήκευση", key="save_profile"):
                uid      = st.session_state.user["localId"]
                new_prof = {"name": new_name, "year": new_year, "direction": new_dir}
                save_profile(uid, new_prof)
                st.session_state.profile = new_prof
                st.success("Αποθηκεύτηκε!")
                st.rerun()

        st.divider()
        st.header("Ιστορικό")
        if st.button("Νέα Συνομιλία", use_container_width=True):
            st.session_state.current_chat_id    = None
            st.session_state.current_chat_title = None
            st.session_state.messages           = []
            st.rerun()

        uid        = st.session_state.user["localId"]
        user_chats = get_user_chats(uid)

        for chat in user_chats:
            try:
                if not chat or not chat.get("id"):
                    continue
                col1, col2 = st.columns([0.8, 0.2])
                with col1:
                    is_current = chat["id"] == st.session_state.current_chat_id
                    btn_type   = "primary" if is_current else "secondary"
                    if st.button(chat.get("title", "Χωρίς τίτλο")[:30], key=f"load_{chat['id']}", type=btn_type, use_container_width=True):
                        st.session_state.current_chat_id    = chat["id"]
                        st.session_state.current_chat_title = chat.get("title", "Χωρίς τίτλο")
                        loaded_chat = get_chat(uid, chat["id"])
                        st.session_state.messages = loaded_chat.get("messages", []) if loaded_chat else []
                        st.rerun()
                with col2:
                    if st.button("✕", key=f"del_{chat['id']}"):
                        delete_chat(uid, chat["id"])
                        if st.session_state.current_chat_id == chat["id"]:
                            st.session_state.current_chat_id = None
                            st.session_state.messages        = []
                        st.rerun()
            except Exception:
                continue

        st.divider()
        with st.expander("Ρυθμίσεις", expanded=False):
            api_key = os.environ.get("GOOGLE_API_KEY")
            if not api_key:
                st.error("Δεν βρέθηκε GOOGLE_API_KEY στο .env")
                st.stop()

            genai.configure(api_key=api_key)
            try:
                models = [
                    m.name.replace("models/", "")
                    for m in genai.list_models()
                    if "generateContent" in m.supported_generation_methods
                    and "gemini" in m.name
                ]
                CHAT_MODEL = st.selectbox("Μοντέλο Gemini", models, key="model_sel")
            except Exception:
                CHAT_MODEL = "gemini-1.5-flash"
                st.warning(f"Χρήση fallback μοντέλου: {CHAT_MODEL}")

            st.caption(f"LLM: {CHAT_MODEL}  ·  Embeddings: {EMBEDDING_MODEL}")

        st.divider()
        if st.button("Αποσύνδεση", use_container_width=True):
            st.session_state.logged_in = False
            st.session_state.user      = None
            st.session_state.profile   = None
            st.session_state.messages  = []
            st.rerun()

    st.title("Ψηφιακός Βοηθός ΤΨΣ")
    if profile:
        st.caption(
            f"Συνδεδεμένος ως **{name}**  ·  "
            f"Έτος εισαγωγής: **{profile.get('year', '—')}**  ·  "
            f"Κατεύθυνση: **{profile.get('direction', '—')}**"
        )

    if not st.session_state.messages:
        welcome_msg = (
            f"Χαίρετε, {name}. Καλώς ήρθατε στον Ψηφιακό Βοηθό του Τμήματος Ψηφιακών Συστημάτων.\n\n"
            "Είμαι εδώ για να σας παρέχω άμεσες και ακριβείς πληροφορίες σχετικά με:\n"
            "- Το Πρόγραμμα Σπουδών και τους ακαδημαϊκούς κανονισμούς\n"
            "- Την κατεύθυνσή σας και τα μαθήματα\n"
            "- Πληροφορίες για τους καθηγητές του τμήματος\n"
            "- Στοιχεία επικοινωνίας της Γραμματείας και της σχολής\n\n"
            "Πώς μπορώ να σας βοηθήσω;"
        )
        st.session_state.messages = [{"role": "assistant", "content": welcome_msg}]

    for msg in st.session_state.messages:
        avatar = "🤖" if msg["role"] == "assistant" else "👤"
        st.chat_message(msg["role"], avatar=avatar).write(msg["content"])

    if user_input := st.chat_input("Πληκτρολογήστε την ερώτησή σας εδώ..."):

        st.chat_message("user", avatar="👤").write(user_input)

        if st.session_state.current_chat_id is None:
            st.session_state.current_chat_id    = uuid.uuid4().hex
            title                               = generate_chat_title(user_input, CHAT_MODEL)
            st.session_state.current_chat_title = title

        st.session_state.messages.append({"role": "user", "content": user_input})
        uid = st.session_state.user["localId"]
        save_chat(uid, st.session_state.current_chat_id, st.session_state.current_chat_title, st.session_state.messages)

        db = load_db()
        if not db:
            msg = (
                "⚠️ Το σύστημα γνώσης δεν είναι διαθέσιμο αυτή τη στιγμή. "
                "Παρακαλώ επικοινωνήστε με τον διαχειριστή του συστήματος."
            )
            st.chat_message("assistant", avatar="🤖").write(msg)
            st.session_state.messages.append({"role": "assistant", "content": msg})
            save_chat(uid, st.session_state.current_chat_id, st.session_state.current_chat_title, st.session_state.messages)
        else:
            with st.spinner("Αναζήτηση στις ακαδημαϊκές πηγές..."):
                try:
                    answer = get_response(user_input, db, CHAT_MODEL, user_context)
                    st.chat_message("assistant", avatar="🤖").write(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                    save_chat(uid, st.session_state.current_chat_id, st.session_state.current_chat_title, st.session_state.messages)
                except Exception as e:
                    st.error(f"Σφάλμα κατά την αναζήτηση: {e}")




if not st.session_state.logged_in:
    page_auth()
elif st.session_state.profile is None:
    page_profile_setup()
else:
    page_chat()
