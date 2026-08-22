import streamlit as st
import os

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate

from langchain_classic.chains import RetrievalQA


# Load API key

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")


# Groq LLM

llm = ChatGroq(
    api_key=groq_api_key,
    model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
    temperature=0
)


st.title("📄 PDF Chatbot using RAG + Groq")


# Upload PDF

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type="pdf"
)


if uploaded_file:


    # Save uploaded PDF temporarily

    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.getbuffer())


    st.success("PDF uploaded successfully")


    # -------------------------
    # Text Extraction
    # -------------------------

    loader = PyPDFLoader("temp.pdf")

    documents = loader.load()


    st.write(
        "Total pages:",
        len(documents)
    )


    # -------------------------
    # Text Chunking
    # -------------------------

    text_splitter = RecursiveCharacterTextSplitter(

        chunk_size=1000,

        chunk_overlap=200

    )


    chunks = text_splitter.split_documents(
        documents
    )


    st.write(
        "Total chunks:",
        len(chunks)
    )


    # -------------------------
    # Embeddings
    # -------------------------

    embeddings = HuggingFaceEmbeddings(

        model_name=
        "sentence-transformers/all-MiniLM-L6-v2"

    )


    # -------------------------
    # Vector Database
    # -------------------------

    vectorstore = Chroma.from_documents(

        documents=chunks,

        embedding=embeddings

    )


    # Retriever

    retriever = vectorstore.as_retriever(

        search_kwargs={
            "k": min(len(chunks), 12)
        }

    )


    # -------------------------
    # RAG Chain
    # -------------------------

    qa_prompt = PromptTemplate.from_template(
        """You answer questions about an uploaded PDF.
Use only the context below. If the question asks what the PDF is about, identify the document type and summarize its main subject.
If the context does not contain the answer, say: I don't know based on the provided PDF.
Do not claim that you cannot identify the PDF when the context provides enough information.

Context:
{context}

Question: {question}

Answer:"""
    )

    qa_chain = RetrievalQA.from_chain_type(

        llm=llm,

        retriever=retriever,

        chain_type="stuff",

        chain_type_kwargs={"prompt": qa_prompt},

        return_source_documents=True

    )


    # Store chain

    st.session_state.qa_chain = qa_chain



# -------------------------
# Question Answering
# -------------------------

if "qa_chain" in st.session_state:


    question = st.chat_input(
        "Ask a question from PDF..."
    )


    if question:


        with st.chat_message("user"):

            st.write(question)



        response = st.session_state.qa_chain.invoke(

            {
                "query": question
            }

        )


        answer = response["result"]


        with st.chat_message("assistant"):

            st.write(answer)