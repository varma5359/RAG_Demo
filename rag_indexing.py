# pip install -U langchain langchain-community langchain-text-splitters langchain-huggingface langchain-chroma sentence-transformers chromadb nltk python-dotenv

import os
import shutil

from dotenv import load_dotenv

# Document loading
from langchain_community.document_loaders import TextLoader

# Chunking
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    NLTKTextSplitter
)

# Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

# Chroma
from langchain_chroma import Chroma


# ============================================================
# 1. CONFIGURATION
# ============================================================

TEXT_PATH = r"D:\RAG\Data\source.txt"

DB_PATH = r"D:\RAG\chroma_db"

# Change this value to:
#
# "recursive"
# "sentence"
# "parent_child"
#
CHUNKING_METHOD = "sentence"


# ============================================================
# 2. LOAD DOCUMENT
# ============================================================

loader = TextLoader(
    TEXT_PATH,
    encoding="utf-8"
)

documents = loader.load()

print("\n==============================")
print("DOCUMENT INFORMATION")
print("==============================")

print("Number of documents:", len(documents))

print("\nOriginal Metadata:")
print(documents[0].metadata)


# ============================================================
# 3. ADD DOCUMENT LEVEL METADATA
# ============================================================

file_name = os.path.basename(TEXT_PATH)

document_id = os.path.splitext(file_name)[0]


for document in documents:

    document.metadata.update({

        "document_id": document_id,

        "file_name": file_name,

        "file_type": "txt",

        "source_type": "text",

        "chunking_method": CHUNKING_METHOD
    })


# ============================================================
# 4. CREATE EMBEDDING MODEL
# ============================================================

print("\n==============================")
print("LOADING EMBEDDING MODEL")
print("==============================")

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
)

text = "NareshIT is a software training institute."

vector = embedding_model.embed_query(text)

print("Dimension:", len(vector))
print("First 10 values:", vector[:10])

print("Embedding Model Loaded")


# ============================================================
# 5. CHUNKING
# ============================================================

print("\n==============================")
print("CHUNKING")
print("==============================")


# ------------------------------------------------------------
# METHOD 1: RECURSIVE CHUNKING
# ------------------------------------------------------------

if CHUNKING_METHOD == "recursive":

    splitter = RecursiveCharacterTextSplitter(

        chunk_size=500,

        chunk_overlap=100,

        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

    chunks = splitter.split_documents(documents)

    for i, chunk in enumerate(chunks):

        chunk.metadata.update({

            "chunk_id": f"chunk_{i}",

            "chunk_index": i,

            "chunk_type": "recursive",

            "parent_id": None,

            "child_id": None
        })


# ------------------------------------------------------------
# METHOD 2: SENTENCE CHUNKING
# ------------------------------------------------------------

elif CHUNKING_METHOD == "sentence":

    splitter = NLTKTextSplitter(

        chunk_size=500,

        chunk_overlap=100
    )

    chunks = splitter.split_documents(documents)

    for i, chunk in enumerate(chunks):

        chunk.metadata.update({

            "chunk_id": f"chunk_{i}",

            "chunk_index": i,

            "chunk_type": "sentence",

            "parent_id": None,

            "child_id": None
        })


# ------------------------------------------------------------
# METHOD 3: PARENT-CHILD CHUNKING
# ------------------------------------------------------------

elif CHUNKING_METHOD == "parent_child":

    # ---------------------------------------------
    # Create larger parent chunks
    # ---------------------------------------------

    parent_splitter = RecursiveCharacterTextSplitter(

        chunk_size=1000,

        chunk_overlap=100
    )

    parent_chunks = parent_splitter.split_documents(documents)


    # ---------------------------------------------
    # Create smaller child chunks
    # ---------------------------------------------

    child_splitter = RecursiveCharacterTextSplitter(

        chunk_size=300,

        chunk_overlap=50
    )


    chunks = []


    for parent_index, parent in enumerate(parent_chunks):

        parent_id = f"parent_{parent_index}"


        # Store parent metadata

        parent.metadata.update({

            "parent_id": parent_id,

            "chunk_type": "parent",

            "parent_index": parent_index
        })


        # Create children

        children = child_splitter.split_documents(
            [parent]
        )


        for child_index, child in enumerate(children):

            child.metadata.update({

                "document_id": document_id,

                "file_name": file_name,

                "file_type": "txt",

                "source_type": "text",

                "chunking_method": "parent_child",

                "chunk_id":
                    f"{parent_id}_child_{child_index}",

                "chunk_index": child_index,

                "chunk_type": "child",

                "parent_id": parent_id,

                "child_id":
                    f"child_{child_index}"
            })


            chunks.append(child)


else:

    raise ValueError(
        "Invalid CHUNKING_METHOD"
    )


# ============================================================
# 6. DISPLAY CHUNKS
# ============================================================

print("\n==============================")
print("CHUNK INFORMATION")
print("==============================")

print("Chunking Method:", CHUNKING_METHOD)

print("Number of Chunks:", len(chunks))


for i, chunk in enumerate(chunks):

    print("\n--------------------------------")
    print("CHUNK", i)
    print("--------------------------------")

    print("\nCONTENT:")

    print(chunk.page_content)

    print("\nMETADATA:")

    print(chunk.metadata)


# ============================================================
# 7. GENERATE EMBEDDINGS
# ============================================================

print("\n==============================")
print("CREATING EMBEDDINGS")
print("==============================")


texts = [
    chunk.page_content
    for chunk in chunks
]


embeddings = embedding_model.embed_documents(
    texts
)


print("Number of embeddings:", len(embeddings))


# ============================================================
# 8. SHOW EMBEDDING DIMENSION
# ============================================================

print("\n==============================")
print("EMBEDDING INFORMATION")
print("==============================")


for i, vector in enumerate(embeddings):

    print("\n--------------------------------")
    print("CHUNK:", i)
    print("--------------------------------")

    print(
        "Embedding Dimension:",
        len(vector)
    )

    print(
        "First 10 Values:"
    )

    print(
        vector[:10]
    )


# ============================================================
# 9. DELETE OLD CHROMA DATABASE
# ============================================================

print("\n==============================")
print("CHROMA DATABASE")
print("==============================")


if os.path.exists(DB_PATH):

    print("Removing old Chroma database...")

    shutil.rmtree(DB_PATH)


# ============================================================
# 10. CREATE CHROMA DATABASE
# ============================================================

vector_db = Chroma.from_documents(

    documents=chunks,

    embedding=embedding_model,

    persist_directory=DB_PATH,

    collection_name="rag_collection"
)


print("\nChroma Database Created")

print("Database Location:")

print(DB_PATH)


# ============================================================
# 11. CHECK STORED DATA
# ============================================================

collection = vector_db._collection


data = collection.get(

    include=[
        "documents",
        "embeddings",
        "metadatas"
    ]
)


print("\n==============================")
print("CHROMA DATABASE INFORMATION")
print("==============================")


print(
    "Total Stored Vectors:",
    len(data["embeddings"])
)


print(
    "Total Stored Documents:",
    len(data["documents"])
)


# ============================================================
# 12. SHOW STORED VECTOR DIMENSION
# ============================================================

embeddings = data["embeddings"]

print("\n==============================")
print("EMBEDDING INFORMATION")
print("==============================")

print("Number of vectors:", len(embeddings))

if len(embeddings) > 0:

    first_vector = embeddings[0]

    print("Vector Dimension:", len(first_vector))

    print("First 10 values:")
    print(first_vector[:10])

# ============================================================
# 13. SIMILARITY SEARCH
# ============================================================

print("\n==============================")
print("SIMILARITY SEARCH")
print("==============================")


query = "Where is NareshIT headquarters?"


results = vector_db.similarity_search(
    query,
    k=3
)


print("\nQuery:")

print(query)


for i, result in enumerate(results):

    print("\n--------------------------------")
    print("RESULT", i + 1)
    print("--------------------------------")

    print("\nContent:")

    print(result.page_content)

    print("\nMetadata:")

    print(result.metadata)


print("\n==============================")
print("RAG INGESTION COMPLETED")
print("==============================")