from groq import Groq
from dotenv import load_dotenv
import os
import json

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


# ============================================================
# 1. GROQ SETUP
# ============================================================

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")

client = Groq(
    api_key=groq_api_key
)

MODEL = "openai/gpt-oss-20b"


# ============================================================
# 2. LOAD DOCUMENT
# ============================================================

loader = TextLoader(
    r"D:\RAG\Data\source.txt",
    encoding="utf-8"
)

documents = loader.load()

print("Document Loaded")


# ============================================================
# 3. CHUNK DOCUMENT
# ============================================================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=50
)

chunks = splitter.split_documents(documents)

print("Number of chunks:", len(chunks))


# ============================================================
# 4. CREATE EMBEDDINGS
# ============================================================

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding Model Loaded")


# ============================================================
# 5. CREATE VECTOR DATABASE
# ============================================================

vector_db = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model
)

print("Vector Database Created")


# ============================================================
# 6. QUESTION
# ============================================================

question = "What is the Headquarter of NareshIT?"


# ============================================================
# 7. RETRIEVE DOCUMENTS
# ============================================================

results = vector_db.similarity_search(
    question,
    k=5
)


# ============================================================
# 8. CREATE CONTEXT
# ============================================================

retrieved_contexts = [
    doc.page_content
    for doc in results
]

context = "\n\n".join(retrieved_contexts)


print("\n==============================")
print("RETRIEVED CONTEXT")
print("==============================")

for i, doc in enumerate(retrieved_contexts, 1):

    print(f"\n--- Context {i} ---")
    print(doc)


# ============================================================
# 9. GENERATE RAG ANSWER
# ============================================================

prompt = f"""
You are a helpful assistant.

Answer the question ONLY using the given context.

Context:
{context}

Question:
{question}

If the answer is not present in the context,
say:

"I don't know based on the provided document."
"""


response = client.chat.completions.create(
    model=MODEL,
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ],
    temperature=0
)


generated_answer = response.choices[0].message.content


print("\n==============================")
print("RAG ANSWER")
print("==============================")

print(generated_answer)


# ============================================================
# 10. REFERENCE ANSWER
# ============================================================

# IMPORTANT:
# Replace this with the correct answer from your source.txt

reference_answer = """
NareshIT is headquartered in Hyderabad.
"""


# ============================================================
# 11. RAG EVALUATION PROMPT
# ============================================================

evaluation_prompt = f"""
You are an expert RAG evaluator.

Evaluate the RAG system using the following metrics.

--------------------------------------------------
1. CONTEXT RELEVANCE
--------------------------------------------------
Are the retrieved contexts relevant to the question?

Score:
1 = completely irrelevant
5 = highly relevant

--------------------------------------------------
2. CONTEXT RECALL
--------------------------------------------------
Does the retrieved context contain the information
needed to answer the question?

Score:
1 = required information missing
5 = required information completely available

--------------------------------------------------
3. CONTEXT PRECISION
--------------------------------------------------
How much of the retrieved context is relevant?

Score:
1 = mostly irrelevant
5 = almost everything is relevant

--------------------------------------------------
4. FAITHFULNESS
--------------------------------------------------
Is the generated answer supported by the retrieved context?

Score:
1 = unsupported
5 = completely supported

--------------------------------------------------
5. ANSWER RELEVANCE
--------------------------------------------------
Does the generated answer directly answer the question?

Score:
1 = does not answer
5 = directly answers

--------------------------------------------------
6. ANSWER CORRECTNESS
--------------------------------------------------
Is the generated answer factually correct compared
with the reference answer?

Score:
1 = completely incorrect
5 = completely correct

--------------------------------------------------

QUESTION:
{question}

REFERENCE ANSWER:
{reference_answer}

RETRIEVED CONTEXT:
{context}

GENERATED ANSWER:
{generated_answer}

Return ONLY valid JSON:

{{
    "context_relevance": {{
        "score": 1,
        "reason": "..."
    }},
    "context_recall": {{
        "score": 1,
        "reason": "..."
    }},
    "context_precision": {{
        "score": 1,
        "reason": "..."
    }},
    "faithfulness": {{
        "score": 1,
        "reason": "..."
    }},
    "answer_relevance": {{
        "score": 1,
        "reason": "..."
    }},
    "answer_correctness": {{
        "score": 1,
        "reason": "..."
    }}
}}
"""


# ============================================================
# 12. JUDGE LLM
# ============================================================

judge_response = client.chat.completions.create(
    model=MODEL,
    messages=[
        {
            "role": "system",
            "content": "You are a strict RAG evaluator."
        },
        {
            "role": "user",
            "content": evaluation_prompt
        }
    ],
    temperature=0,
    response_format={
        "type": "json_object"
    }
)


# ============================================================
# 13. PARSE EVALUATION
# ============================================================

evaluation_result = json.loads(
    judge_response.choices[0].message.content
)


# ============================================================
# 14. PRINT RESULTS
# ============================================================

print("\n==============================")
print("RAG EVALUATION RESULTS")
print("==============================")


for metric, result in evaluation_result.items():

    print(f"\n{metric.upper()}")

    print(
        "Score :",
        result["score"],
        "/ 5"
    )

    print(
        "Reason:",
        result["reason"]
    )