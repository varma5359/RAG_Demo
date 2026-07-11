                 WITHOUT RAG

Question
   |
   ↓
Groq LLM
   |
   ↓
Answer (may not know private data)



                 WITH RAG



                source.txt
                    |
                    ↓
              Document Loader
                    |
                    ↓
               Text Chunks
                    |
                    ↓
              Embedding Model
                    |
                    ↓
             Vector Database
              (ChromaDB)


User Question
       |
       ↓
Embedding Conversion
       |
       ↓
Similarity Search
       |
       ↓
Relevant Chunks
       |
       ↓
Prompt + Context
       |
       ↓
Groq Llama Model
       |
       ↓
Final Answer






| Library               | Role                                       |
| --------------------- | ------------------------------------------ |
| Groq                  | Calls the LLM for answer generation        |
| TextLoader            | Reads documents                            |
| TextSplitter          | Breaks large documents into smaller pieces |
| HuggingFaceEmbeddings | Converts text into numerical vectors       |
| Chroma                | Stores and searches vectors                |


The LLM is used only for:
---------------------------
understanding the question
generating the final response

Important  point:
  => The LLM does not search your documents. RAG gives the relevant information to the LLM.






# RAG (Retrieval-Augmented Generation) Question Answering System

## Project Overview

This project demonstrates a **Retrieval-Augmented Generation (RAG)** based question-answering system using:

- Groq LLM
- LangChain
- HuggingFace Sentence Transformers
- ChromaDB Vector Database

The goal of this project is to allow an LLM to answer questions using **private documents** instead of depending only on its training knowledge.

---

# What is RAG?

RAG stands for **Retrieval-Augmented Generation**.

RAG combines two processes:

1. **Retrieval**
   - Searching relevant information from external documents.

2. **Generation**
   - Using an LLM to generate a natural language response.

### Interview Definition

> RAG is a technique where relevant information is retrieved from an external knowledge source and provided as context to an LLM to generate accurate and grounded answers.

---

# Problem Statement

Large Language Models (LLMs) have general knowledge but they do not know private company data.

Examples:

- Company documents
- Internal policies
- Product manuals
- Research papers
- College information


Example document:

```
NareshIT headquarters is located in Hyderabad.
```

User Question:

```
What is the headquarters of NareshIT?
```

A normal LLM may not know this information.

---

# Without RAG

## Architecture

```
User Question
       |
       |
       v
      LLM
       |
       |
       v
    Answer
```

## Flow

1. User asks a question.
2. Question is directly sent to LLM.
3. LLM generates an answer based on training data.

## Problems

### 1. No Private Data Access

LLM cannot access:

- Internal documents
- Company files
- Updated information


### 2. Hallucination

LLM may generate incorrect information.

Example:

```
Question:
What is our company leave policy?

LLM:
Employees get 30 days leave.
```

But actual policy may be different.

---

# With RAG

## Architecture

```
                 Documents
                     |
                     |
                     v
              Document Loader
                     |
                     |
                     v
                Chunking
                     |
                     |
                     v
            Embedding Generation
                     |
                     |
                     v
             Vector Database
               (ChromaDB)



User Question
       |
       |
       v
Question Embedding
       |
       |
       v
Similarity Search
       |
       |
       v
Relevant Documents
       |
       |
       v
Context + Question
       |
       |
       v
       LLM
       |
       |
       v
    Final Answer
```

---

# RAG Pipeline Explanation

## 1. Document Loading

The first step is loading external knowledge sources.

Supported sources:

- TXT files
- PDFs
- Word documents
- Websites


Example:

```
source.txt

NareshIT headquarters is located in Hyderabad.
```

Tool:

```
TextLoader
```

---

# 2. Text Chunking

Large documents are divided into smaller pieces.

Why?

- LLM has token limits.
- Retrieval becomes faster.
- Only relevant information is sent to the LLM.


Example:

Before:

```
500 page PDF
```

After:

```
Chunk 1
Chunk 2
Chunk 3
```

Tool:

```
RecursiveCharacterTextSplitter
```

---

# 3. Embeddings

Embeddings convert text into numerical vectors.

Example:

Text:

```
NareshIT headquarters is Hyderabad.
```

Converted into:

```
[0.23, 0.45, 0.67, 0.12....]
```

The vector represents the semantic meaning of the text.

---

# Why Use Embedding Models?

Traditional NLP techniques:

- Word2Vec
- GloVe
- FastText

are also embedding techniques.

However:

## Word2Vec

```
Word --> Vector
```

Example:

```
king --> vector
queen --> vector
```

It understands word relationships.

---

## Modern Sentence Embeddings

RAG requires:

```
Sentence --> Vector
Document --> Vector
```

Example:

Question:

```
Where is NareshIT located?
```

Document:

```
NareshIT headquarters is Hyderabad.
```

The embedding model understands both have similar meaning.

Therefore, modern sentence transformer models are preferred for RAG.

---

# 4. Embedding Model Used

Model:

```
sentence-transformers/all-MiniLM-L6-v2
```

Purpose:

Convert:

```
Text
 |
 v
Vector Representation
```

The vector is used for semantic search.

---

# 5. Vector Database

The generated embeddings are stored in a vector database.

Used in this project:

```
ChromaDB
```

Other examples:

- FAISS
- Pinecone
- Weaviate


Example storage:

```
Vector                    Text

[0.23,0.45]    NareshIT headquarters Hyderabad

[0.67,0.22]    Java training information
```

---

# 6. Retrieval

User Question:

```
What is the headquarters of NareshIT?
```

The question is converted into a vector.

The vector database compares:

```
Question Vector

        VS

Document Vectors
```

The most relevant documents are retrieved.

Example:

Retrieved Context:

```
NareshIT headquarters is located in Hyderabad.
```

---

# 7. Prompt Augmentation

The retrieved information is added to the prompt.

Example:

```
Context:

NareshIT headquarters is located in Hyderabad.


Question:

What is the headquarters of NareshIT?
```

---

# 8. Answer Generation

The Groq LLM receives:

- User question
- Retrieved context


Final response:

```
The headquarters of NareshIT is located in Hyderabad.
```

---

# Technology Stack

| Component       |       Technology |
|---              |               ---|
| Programming Language    | Python |
| LLM | Groq Llama |
| Framework | LangChain |
| Embedding Model | HuggingFace Sentence Transformer |
| Vector Database | ChromaDB |
| Data Source | TXT / PDF |

---

# Project Flow

```
Document
   |
   v
Text Loader
   |
   v
Text Splitter
   |
   v
Embedding Model
   |
   v
Chroma Vector Database


Question
   |
   v
Similarity Search
   |
   v
Retrieved Context
   |
   v
Groq LLM
   |
   v
Final Answer
```

---

# Project Structure

```
RAG_Project/

│
├── source.txt
│
├── rag_demo.py
│
├── .env
│
├── requirements.txt
│
└── README.md
```

---

# Environment Setup

Install dependencies:

```bash
pip install groq
pip install langchain
pip install langchain-community
pip install langchain-text-splitters
pip install langchain-huggingface
pip install chromadb
pip install sentence-transformers
pip install python-dotenv
```

---

# API Key Configuration

Create `.env` file:

```
GROQ_API_KEY=your_groq_api_key
```

Load it in Python:

```python
from dotenv import load_dotenv
import os

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
```

---

# Interview Questions

## Why do we need RAG?

LLMs have general knowledge but cannot access private or updated company information. RAG provides external knowledge during query time.

---

## What problem does RAG solve?

- Reduces hallucination
- Uses private documents
- Provides updated information

---

## RAG vs Fine-tuning

| Fine-tuning | RAG |
|-|-|
| Changes model weights | Does not change model |
| Requires training | Uses retrieval |
| Expensive | Less expensive |
| Changes behavior | Adds knowledge |

---

## Why use embeddings?

Embeddings convert text into numerical vectors so that semantic similarity can be calculated.

---

## Why use Vector Database?

Vector databases store embeddings and perform fast similarity searches.

---

## Limitations of RAG

- Poor retrieval gives poor answers.
- Bad chunking affects performance.
- Embedding quality affects accuracy.
- Large documents increase cost.

---

## How to Improve RAG?

- Better chunking strategy
- Better embedding models
- Metadata filtering
- Hybrid search
- Re-ranking
- Query rewriting
- Prompt optimization

---

# One Minute Interview Explanation

I developed a RAG-based question-answering system.

Initially, I created a baseline without RAG where user queries were directly sent to an LLM. The model could not answer questions related to private documents.

Then I implemented RAG by loading documents, splitting them into chunks, generating embeddings using a sentence transformer model, storing embeddings in ChromaDB, retrieving relevant information using similarity search, and passing the retrieved context with the user query to the Groq LLM.

This improved response accuracy and reduced hallucination because the model generated answers based on retrieved knowledge.