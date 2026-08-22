
# pip install -U langchain-chroma
# pip install pymysql
# pip install beautifulsoup4
# pip install python-docx
# pip install jq
# pip install pypdf
import os
import shutil
import json

from dotenv import load_dotenv
from groq import Groq

# ============================================================
# DOCUMENT LOADERS
# ============================================================

from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    WebBaseLoader,
    JSONLoader
)

from langchain_community.document_loaders import Docx2txtLoader

# ============================================================
# MYSQL
# ============================================================

import pymysql
from langchain_core.documents import Document

# ============================================================
# CHUNKING
# ============================================================

from langchain_text_splitters import RecursiveCharacterTextSplitter

# ============================================================
# EMBEDDINGS
# ============================================================

from langchain_huggingface import HuggingFaceEmbeddings

# ============================================================
# CHROMA
# ============================================================

from langchain_chroma import Chroma


# ============================================================
# 1. CONFIGURATION
# ============================================================

TEXT_PATH = r"D:\RAG\data\source.txt"

PDF_PATH = r"D:\RAG\Data\invoice_51109362.pdf"

DOCX_PATH = r"D:\RAG\data\company.docx"

JSON_PATH = r"D:\RAG\data\company.json"

DB_PATH = r"D:\RAG\chroma_db"

COLLECTION_NAME = "multi_source_rag"


# ============================================================
# 2. GROQ API
# ============================================================

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")

client = Groq(
    api_key=groq_api_key
)


# ============================================================
# 3. LOAD TXT
# ============================================================

def load_txt():

    print("\nLoading TXT...")

    loader = TextLoader(
        TEXT_PATH,
        encoding="utf-8"
    )

    docs = loader.load()

    for doc in docs:

        doc.metadata.update({

            "source_type": "txt",

            "file_name": os.path.basename(
                TEXT_PATH
            ),

            "file_type": "txt",

            "source": TEXT_PATH
        })

    print("TXT documents:", len(docs))

    return docs


# ============================================================
# 4. LOAD PDF
# ============================================================

def load_pdf():

    print("\nLoading PDF...")

    loader = PyPDFLoader(
        PDF_PATH
    )

    docs = loader.load()

    for doc in docs:

        doc.metadata.update({

            "source_type": "pdf",

            "file_name": os.path.basename(
                PDF_PATH
            ),

            "file_type": "pdf",

            "source": PDF_PATH
        })

    print("PDF pages:", len(docs))

    return docs


# ============================================================
# 5. LOAD DOCX
# ============================================================

def load_docx():

    print("\nLoading DOCX...")

    loader = Docx2txtLoader(
        DOCX_PATH
    )

    docs = loader.load()

    for doc in docs:

        doc.metadata.update({

            "source_type": "docx",

            "file_name": os.path.basename(
                DOCX_PATH
            ),

            "file_type": "docx",

            "source": DOCX_PATH
        })

    print("DOCX documents:", len(docs))

    return docs


# ============================================================
# 6. LOAD JSON
# ============================================================

def load_json():

    print("\nLoading JSON...")

    loader = JSONLoader(

        file_path=JSON_PATH,

        jq_schema=".[]",

        text_content=False
    )

    docs = loader.load()

    for doc in docs:

        doc.metadata.update({

            "source_type": "json",

            "file_name": os.path.basename(
                JSON_PATH
            ),

            "file_type": "json",

            "source": JSON_PATH
        })

    print("JSON documents:", len(docs))

    return docs


# ============================================================
# 7. LOAD URL
# ============================================================

def load_url():

    print("\nLoading URL...")

    url = (
        "https://en.wikipedia.org/wiki/"
        "Artificial_intelligence"
    )

    loader = WebBaseLoader(
        url
    )

    docs = loader.load()

    for doc in docs:

        doc.metadata.update({

            "source_type": "url",

            "file_name": None,

            "file_type": "html",

            "source": url,

            "url": url
        })

    print("URL documents:", len(docs))

    return docs


# ============================================================
# 8. LOAD MYSQL
# ============================================================

def load_mysql():

    print("\nLoading MySQL...")

    connection = pymysql.connect(

        host="localhost",

        user="root",

        password="Ravi@123",

        database="company_db",

        cursorclass=pymysql.cursors.DictCursor
    )

    cursor = connection.cursor()

    query = """
        SELECT
            employee_id,
            employee_name,
            department,
            designation,
            salary,
            location
        FROM employees
    """

    cursor.execute(query)

    rows = cursor.fetchall()

    documents = []

    for row in rows:

        # ----------------------------------------
        # Convert database row into text
        # ----------------------------------------

        content = f"""
Employee ID: {row['employee_id']}
Employee Name: {row['employee_name']}
Department: {row['department']}
Designation: {row['designation']}
Salary: {row['salary']}
Location: {row['location']}
"""

        # ----------------------------------------
        # Metadata
        # ----------------------------------------

        metadata = {

            "source_type": "mysql",

            "source": "mysql://localhost/company_db",

            "table": "employees",

            "row_id": row["employee_id"],

            "department": row["department"],

            "location": row["location"],

            "record_type": "employee"
        }

        documents.append(
            Document(
                page_content=content,
                metadata=metadata
            )
        )

    cursor.close()

    connection.close()

    print(
        "MySQL rows:",
        len(documents)
    )

    return documents


# ============================================================
# 9. LOAD ALL SOURCES
# ============================================================

all_documents = []


# TXT
if os.path.exists(TEXT_PATH):

    all_documents.extend(
        load_txt()
    )


# PDF
if os.path.exists(PDF_PATH):

    all_documents.extend(
        load_pdf()
    )


# DOCX
if os.path.exists(DOCX_PATH):

    all_documents.extend(
        load_docx()
    )


# JSON
if os.path.exists(JSON_PATH):

    all_documents.extend(
        load_json()
    )


# URL

all_documents.extend(
    load_url()
)


# MYSQL

all_documents.extend(
    load_mysql()
)


print("\n================================")
print("TOTAL DOCUMENTS")
print("================================")

print(
    "Total source documents:",
    len(all_documents)
)


# ============================================================
# 10. CHUNKING
# ============================================================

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


chunks = splitter.split_documents(
    all_documents
)


# ============================================================
# 11. ADD CHUNK METADATA
# ============================================================

for i, chunk in enumerate(chunks):

    chunk.metadata.update({

        "chunk_id": f"chunk_{i}",

        "chunk_index": i,

        "chunk_type": "recursive",

        "chunk_size": len(
            chunk.page_content
        )
    })


print("\n================================")
print("CHUNK INFORMATION")
print("================================")

print(
    "Total chunks:",
    len(chunks)
)


# ============================================================
# 12. SHOW CHUNKS
# ============================================================

for i, chunk in enumerate(chunks):

    print("\n--------------------------------")
    print("CHUNK:", i)
    print("--------------------------------")

    print(
        chunk.page_content[:300]
    )

    print("\nMetadata:")

    print(
        chunk.metadata
    )


# ============================================================
# 13. EMBEDDING MODEL
# ============================================================

print("\n================================")
print("LOADING EMBEDDING MODEL")
print("================================")


embedding_model = HuggingFaceEmbeddings(

    model_name=
    "sentence-transformers/all-MiniLM-L6-v2"
)


# ============================================================
# 14. CHECK EMBEDDING DIMENSION
# ============================================================

test_vector = embedding_model.embed_query(

    "Test embedding"
)


print(
    "Embedding dimension:",
    len(test_vector)
)


# ============================================================
# 15. REMOVE OLD CHROMA DATABASE
# ============================================================

if os.path.exists(DB_PATH):

    print(
        "\nRemoving old Chroma database..."
    )

    shutil.rmtree(
        DB_PATH
    )


# ============================================================
# 16. CREATE CHROMA DATABASE
# ============================================================

print("\n================================")
print("CREATING CHROMA DATABASE")
print("================================")


vector_db = Chroma.from_documents(

    documents=chunks,

    embedding=embedding_model,

    persist_directory=DB_PATH,

    collection_name=COLLECTION_NAME
)


print(
    "Vector database created."
)


# ============================================================
# 17. CHECK DATABASE
# ============================================================

collection = vector_db._collection


print(
    "Total stored vectors:",
    collection.count()
)


# ============================================================
# 18. USER QUESTION
# ============================================================

question = input(
    "\nEnter your question: "
)


# ============================================================
# 19. SIMILARITY SEARCH
# ============================================================

results = vector_db.similarity_search(

    question,

    k=5
)


# ============================================================
# 20. DISPLAY RETRIEVED DOCUMENTS
# ============================================================

print("\n================================")
print("RETRIEVED DOCUMENTS")
print("================================")


for i, doc in enumerate(results):

    print("\n--------------------------------")
    print("RESULT:", i + 1)
    print("--------------------------------")

    print("\nCONTENT:")

    print(
        doc.page_content
    )

    print("\nMETADATA:")

    print(
        doc.metadata
    )


# ============================================================
# 21. CREATE CONTEXT
# ============================================================

context = "\n\n".join(

    [
        f"""
SOURCE TYPE:
{doc.metadata.get('source_type')}

SOURCE:
{doc.metadata.get('source')}

CONTENT:
{doc.page_content}
"""
        for doc in results
    ]
)


# ============================================================
# 22. GROQ PROMPT
# ============================================================

prompt = f"""

You are a helpful RAG assistant.

Answer the user's question using ONLY
the provided context.

If the answer is not available in the
context, say:

"I don't know based on the provided data."

CONTEXT:

{context}


QUESTION:

{question}

"""


# ============================================================
# 23. GROQ
# ============================================================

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


# ============================================================
# 24. FINAL ANSWER
# ============================================================

print("\n================================")
print("FINAL ANSWER")
print("================================")

print(
    response.choices[0].message.content
)