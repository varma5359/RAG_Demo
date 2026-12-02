# Install required packages first:
# pip install groq langchain langchain-community langchain-text-splitters
# pip install langchain-huggingface chromadb sentence-transformers


# ==============================
# Import Libraries
# ==============================

from groq import Groq

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


# ==============================
# Groq API Setup
# ==============================

from dotenv import load_dotenv
import os
from pathlib import Path

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

client = Groq(
    api_key=groq_api_key
)


# ==============================
# Step 1: Load Text Document
# ==============================

# TEXT FILE LOADER

# source_path = Path(__file__).resolve().parent / "Data" / "source.txt"
# loader = TextLoader(str(source_path), encoding="utf-8")

# documents = loader.load()

# print("Document Loaded Successfully")


# PDF FILE LOADER

from langchain_community.document_loaders import PyPDFLoader
pdf_path = Path(__file__).resolve().parent / "Data" / "invoice_51109362.pdf"

loader = PyPDFLoader(pdf_path)
documents = loader.load()

print("PDF Loaded")
print("Number of pages:", len(documents))



# ==============================
# Step 2: Split Document into Chunks
# ==============================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=50
)

chunks = splitter.split_documents(documents)

print("Number of chunks:", len(chunks))


# ==============================
# Step 3: Create Embeddings
# ==============================

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2" # 384 dimensions
)

print("Embedding Model Loaded")


# ==============================
# Step 4: Store Embeddings in ChromaDB
# ==============================

vector_db = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
)

print("Vector Database Created")

# ==============================
# Step 5: Retrieve Relevant Documents
# ==============================

question = input('Enter your prompt:')


results = vector_db.similarity_search(
    question,
    k=5
)


context = "\n\n".join(
    [doc.page_content for doc in results]
)


print("\nRetrieved Context:")
# print(context)



# ==============================
# Step 6: Send Context + Question to Groq
# ==============================

prompt = f"""
You are a helpful assistant.

Answer the question only using the given context.

Context:
{context}

Question: {question}

If the answer is not present in the context, say:
"I don't know based on the provided document."
"""


response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ],
    temperature=0
)


# ==============================
# Final Answer
# ==============================

print("\nAnswer:")
print(response.choices[0].message.content)
