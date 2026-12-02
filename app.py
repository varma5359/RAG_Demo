import csv
import io
import json
import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
st.set_page_config(page_title="Multi-Source RAG Chat", layout="wide")
st.title("Multi-Source Chat: LLM + RAG")
st.caption("Chat with an LLM directly, or ground answers in your files, URLs, and database.")


def load_uploads(files):
    """Load uploaded TXT, Markdown, PDF, DOCX, JSON, and CSV files."""
    documents = []
    for uploaded in files:
        name = Path(uploaded.name).name
        suffix = Path(name).suffix.lower()
        raw = uploaded.getvalue()
        metadata = {"source": name, "file_name": name, "source_type": suffix.lstrip(".")}
        if suffix in {".txt", ".md", ".markdown"}:
            documents.append(Document(page_content=raw.decode("utf-8", errors="replace"), metadata=metadata))
        elif suffix == ".json":
            data = json.loads(raw.decode("utf-8-sig"))
            documents.append(Document(page_content=json.dumps(data, ensure_ascii=False, indent=2), metadata=metadata))
        elif suffix == ".csv":
            rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
            content = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
            documents.append(Document(page_content=content, metadata=metadata))
        elif suffix in {".pdf", ".docx"}:
            with tempfile.TemporaryDirectory() as temp_dir:
                path = Path(temp_dir) / name
                path.write_bytes(raw)
                if suffix == ".pdf":
                    from langchain_community.document_loaders import PyPDFLoader

                    loaded = PyPDFLoader(str(path)).load()
                else:
                    from langchain_community.document_loaders import Docx2txtLoader

                    loaded = Docx2txtLoader(str(path)).load()
                for doc in loaded:
                    doc.metadata.update(metadata)
                documents.extend(loaded)
        else:
            st.warning(f"Skipped unsupported file: {name}")
    return documents


def load_urls(url_text):
    documents = []
    urls = [line.strip() for line in url_text.splitlines() if line.strip()]
    for url in urls:
        from langchain_community.document_loaders import WebBaseLoader

        loaded = WebBaseLoader(url).load()
        for doc in loaded:
            doc.metadata.update({"source": url, "url": url, "source_type": "url"})
        documents.extend(loaded)
    return documents


def load_mysql(host, port, database, user, password, query):
    import pymysql

    connection = pymysql.connect(
        host=host, port=port, database=database, user=user, password=password, cursorclass=pymysql.cursors.DictCursor, connect_timeout=10
    )
    try:
        with connection.cursor() as cursor:
            cursor.execute(query)
            rows = cursor.fetchall()
    finally:
        connection.close()
    return [
        Document(
            page_content=json.dumps(row, ensure_ascii=False, default=str),
            metadata={"source": f"mysql://{host}/{database}", "source_type": "mysql"},
        )
        for row in rows
    ]


def answer_question(question, mode, model, api_key, history, vectorstore=None, top_k=5):
    llm = ChatGroq(api_key=api_key, model=model, temperature=0)
    recent_history = "\n".join(f"{item['role']}: {item['content']}" for item in history[-8:])
    context = ""
    sources = []
    if mode == "LLM + RAG":
        if vectorstore is None:
            raise ValueError("Add sources and click Build knowledge base before asking a RAG question.")
        docs = vectorstore.similarity_search(question, k=top_k)
        context = "\n\n".join(doc.page_content for doc in docs)
        sources = list(dict.fromkeys(str(doc.metadata.get("source", "Unknown")) for doc in docs))
        prompt = f"""Answer using only the supplied context. If it does not contain the answer, say you do not know based on the provided data.
Context:\n{context}\n\nRecent conversation:\n{recent_history}\n\nQuestion: {question}"""
    else:
        prompt = f"""Answer the user's question clearly and helpfully.
Recent conversation:\n{recent_history}\n\nQuestion: {question}"""
    return llm.invoke(prompt).content, sources


with st.sidebar:
    st.header("Chat settings")
    mode = st.radio("Answer mode", ["LLM + RAG", "LLM only"], help="LLM only answers from its general knowledge.")
    model = st.text_input("Groq model", value=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"))
    api_key = st.text_input("Groq API key", value=os.getenv("GROQ_API_KEY", ""), type="password")
    top_k = st.slider("Retrieved chunks", min_value=1, max_value=12, value=5)

if mode == "LLM + RAG":
    st.subheader("Knowledge sources")
    uploads = st.file_uploader("Upload files", type=["txt", "md", "markdown", "pdf", "docx", "json", "csv"], accept_multiple_files=True)
    url_text = st.text_area("Web URLs (one per line)", placeholder="https://example.com/article")
    with st.expander("Optional MySQL source"):
        use_mysql = st.checkbox("Include MySQL query results")
        mysql_host = st.text_input("Host", value="localhost")
        mysql_port = st.number_input("Port", min_value=1, max_value=65535, value=3306)
        mysql_database = st.text_input("Database")
        mysql_user = st.text_input("Username")
        mysql_password = st.text_input("Password", type="password")
        mysql_query = st.text_area("Read-only SELECT query", value="SELECT * FROM employees LIMIT 100")
    if st.button("Build knowledge base", type="primary"):
        documents = []
        try:
            documents.extend(load_uploads(uploads or []))
            if url_text.strip():
                documents.extend(load_urls(url_text))
            if use_mysql:
                if not all([mysql_host, mysql_database, mysql_user, mysql_password]):
                    st.error("Fill in the MySQL connection details.")
                    st.stop()
                if not mysql_query.lstrip().lower().startswith("select"):
                    st.error("Only SELECT queries are allowed.")
                    st.stop()
                documents.extend(load_mysql(mysql_host, int(mysql_port), mysql_database, mysql_user, mysql_password, mysql_query))
            if not documents:
                st.error("Upload at least one file or provide a URL or MySQL source.")
            else:
                splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150)
                chunks = splitter.split_documents(documents)
                from langchain_huggingface import HuggingFaceEmbeddings
                from langchain_chroma import Chroma

                embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
                st.session_state.vectorstore = Chroma.from_documents(chunks, embeddings)
                st.success(f"Knowledge base ready: {len(documents)} documents, {len(chunks)} chunks.")
        except Exception as error:
            st.error(f"Could not build the knowledge base: {error}")
            st.exception(error)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            st.caption("Sources: " + ", ".join(message["sources"]))

if question := st.chat_input("Ask a question"):
    st.session_state.chat_history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            if not api_key:
                raise ValueError("Set your Groq API key in the sidebar or GROQ_API_KEY in .env.")
            with st.spinner("Thinking..."):
                answer, sources = answer_question(
                    question, mode, model, api_key, st.session_state.chat_history[:-1], st.session_state.get("vectorstore"), top_k
                )
            st.markdown(answer)
            if sources:
                st.caption("Sources: " + ", ".join(sources))
            st.session_state.chat_history.append({"role": "assistant", "content": answer, "sources": sources})
        except Exception as error:
            st.error(str(error))
