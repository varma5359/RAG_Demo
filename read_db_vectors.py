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

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

client = Groq(
    api_key=groq_api_key
)

# TEXT FILE LOADER

from langchain_community.document_loaders import PyPDFLoader
text_path = r"D:\RAG\source.txt"


loader = TextLoader(text_path)
documents = loader.load()

print("Text Loaded")
print("Number of documents:", len(documents))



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
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding Model Loaded")



# ==============================
# Step 4: Store Embeddings in ChromaDB
# ==============================

vector_db = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory=r"D:\RAG\chroma_db" # to save the database to disk
)

print("Vector Database Created")


# Open Existing Chroma Database  
from langchain_community.vectorstores import Chroma


vector_db = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embedding_model
)

# View Stored Documents
# Chroma provides access to the stored data.

# Access Chroma Collection

collection = vector_db._collection


data = collection.get(
    include=[
        "documents",
        "embeddings",
        "metadatas"
    ]
)


print(data.keys())


# ------------------------------
# View Stored Documents
# ------------------------------

documents = data["documents"]

for i, doc in enumerate(documents):

    print("======================")
    print("Chunk:", i)
    print(doc)



# ------------------------------
# View Embeddings
# ------------------------------

embeddings = data["embeddings"]


for i, vector in enumerate(embeddings):

    print("======================")
    print("Vector:", i)

    print("Vector Dimension:", len(vector))

    print("First 10 values:")
    print(vector[:10])



# ------------------------------
# View Metadata
# ------------------------------

metadata = data["metadatas"]


for i, meta in enumerate(metadata):

    print("======================")
    print("Metadata:", i)
    print(meta)