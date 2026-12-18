import os, tempfile
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

# --- API key: local .env first, then Streamlit secrets (for deployment) ---
load_dotenv()
key = os.getenv("GOOGLE_API_KEY")
if not key:
    try:
        key = st.secrets["GOOGLE_API_KEY"]
    except Exception:
        key = ""
os.environ["GOOGLE_API_KEY"] = key

st.title("Chat with your PDF")

if not key:
    st.error("GOOGLE_API_KEY not found. Add it to your .env file or Streamlit secrets.")
    st.stop()


def get_text(content):
    """Gemini can return a plain string or a list of content blocks."""
    if isinstance(content, str):
        return content
    return "".join(
        b.get("text", "") if isinstance(b, dict) else str(b) for b in content
    )


@st.cache_resource
def build_index(file_bytes):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
        f.write(file_bytes)
    pages = PyPDFLoader(f.name).load()
    os.remove(f.name)  # clean up the temp file
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    chunks = splitter.split_documents(pages)
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    return FAISS.from_documents(chunks, embeddings)


file = st.file_uploader("Upload a PDF", type="pdf")
if file:
    index = build_index(file.getvalue())
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

    if "history" not in st.session_state:
        st.session_state.history = []
    for role, text in st.session_state.history:
        st.chat_message(role).write(text)

    if q := st.chat_input("Ask something about the PDF"):
        st.chat_message("user").write(q)

        docs = index.similarity_search(q, k=4)
        context = "\n\n".join(
            f"[page {d.metadata.get('page', 0) + 1}] {d.page_content}" for d in docs
        )
        prompt = (
            "Answer using ONLY the context below. If the answer is not there, say you "
            "couldn't find it in the document. Mention page numbers.\n\n"
            f"Context:\n{context}\n\nQuestion: {q}"
        )

        answer = get_text(llm.invoke(prompt).content)
        st.chat_message("assistant").write(answer)

        with st.expander("Sources"):
            for d in docs:
                st.caption(f"Page {d.metadata.get('page', 0) + 1}")
                st.write(d.page_content[:300] + "...")

        st.session_state.history += [("user", q), ("assistant", answer)]