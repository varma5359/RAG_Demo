from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

DB_PATH = r"D:\RAG\chroma_db"

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_db = Chroma(
    persist_directory=DB_PATH,
    collection_name="rag_collection",
    embedding_function=embedding_model
)

print("Chroma DB opened successfully!")
print('----'*15)
collection = vector_db._collection

print("Collection name:", collection.name)
print("Total vectors:", collection.count())