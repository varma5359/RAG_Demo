# ============================================================
# LLM GENERATION + TEXT SIMILARITY EVALUATION
# ============================================================

# Install:
#
# pip install groq
# pip install python-dotenv
# pip install nltk
# pip install rouge-score
# pip install sentence-transformers
# pip install bert-score
# pip install scikit-learn


# ============================================================
# IMPORTS
# ============================================================

from groq import Groq
from dotenv import load_dotenv

from nltk.translate.bleu_score import (
    sentence_bleu,
    SmoothingFunction
)

from nltk.translate.meteor_score import meteor_score

from rouge_score import rouge_scorer

from sentence_transformers import SentenceTransformer

from sklearn.metrics.pairwise import cosine_similarity

from bert_score import score as bert_score

import nltk
import os


# ============================================================
# NLTK DATA
# ============================================================

nltk.download("wordnet")
nltk.download("omw-1.4")


# ============================================================
# 1. LOAD GROQ API KEY
# ============================================================

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")


client = Groq(
    api_key=groq_api_key
)


# ============================================================
# 2. MODEL
# ============================================================

MODEL = "openai/gpt-oss-20b"


# ============================================================
# 3. QUESTION
# ============================================================

question = """
What is RAG in Generative AI?
Explain it in simple terms.
"""


# ============================================================
# 4. REFERENCE ANSWER
# ============================================================

reference = """
RAG retrieves relevant documents and uses the retrieved
information to generate a grounded answer.
"""


# ============================================================
# 5. GENERATE ANSWER USING LLM
# ============================================================

response = client.chat.completions.create(

    model=MODEL,

    messages=[
        {
            "role": "user",
            "content": question
        }
    ],

    temperature=0
)


# Get generated answer

generated = response.choices[0].message.content


# ============================================================
# 6. DISPLAY QUESTION
# ============================================================

print("\n==========================================")
print("QUESTION")
print("==========================================")

print(question)


# ============================================================
# 7. DISPLAY REFERENCE
# ============================================================

print("\n==========================================")
print("REFERENCE ANSWER")
print("==========================================")

print(reference)


# ============================================================
# 8. DISPLAY LLM GENERATED ANSWER
# ============================================================

print("\n==========================================")
print("LLM GENERATED ANSWER")
print("==========================================")

print(generated)


# ============================================================
# 9. EXACT MATCH
# ============================================================

def exact_match(reference, generated):

    reference = reference.strip().lower()

    generated = generated.strip().lower()

    return int(reference == generated)


exact_score = exact_match(
    reference,
    generated
)


print("\n==========================================")
print("1. EXACT MATCH")
print("==========================================")

print("Score:", exact_score)


# ============================================================
# 10. TOKENIZE
# ============================================================

reference_tokens = reference.lower().split()

generated_tokens = generated.lower().split()


# ============================================================
# 11. BLEU
# ============================================================

smooth = SmoothingFunction().method1


bleu_score = sentence_bleu(

    [reference_tokens],

    generated_tokens,

    smoothing_function=smooth
)


print("\n==========================================")
print("2. BLEU")
print("==========================================")

print(
    "Score:",
    round(bleu_score, 4)
)


# ============================================================
# 12. ROUGE
# ============================================================

scorer = rouge_scorer.RougeScorer(

    [
        "rouge1",
        "rouge2",
        "rougeL"
    ],

    use_stemmer=True
)


rouge_scores = scorer.score(

    reference,

    generated
)


print("\n==========================================")
print("3. ROUGE")
print("==========================================")


for metric, score in rouge_scores.items():

    print(
        metric,
        "F1:",
        round(score.fmeasure, 4)
    )


# ============================================================
# 13. SEMANTIC SIMILARITY
# ============================================================

print("\nLoading embedding model...")


embedding_model = SentenceTransformer(

    "sentence-transformers/all-MiniLM-L6-v2"
)


# Reference → vector

reference_embedding = embedding_model.encode(

    [reference]
)


# Generated → vector

generated_embedding = embedding_model.encode(

    [generated]
)


# Compare vectors

semantic_score = cosine_similarity(

    reference_embedding,

    generated_embedding

)[0][0]


print("\n==========================================")
print("4. SEMANTIC SIMILARITY")
print("==========================================")


print(
    "Cosine Similarity:",
    round(float(semantic_score), 4)
)


# ============================================================
# 14. BERTSCORE
# ============================================================

print("\nCalculating BERTScore...")


P, R, F1 = bert_score(

    [generated],

    [reference],

    lang="en"
)


print("\n==========================================")
print("5. BERTSCORE")
print("==========================================")


print(
    "Precision:",
    round(float(P[0]), 4)
)


print(
    "Recall:",
    round(float(R[0]), 4)
)


print(
    "F1:",
    round(float(F1[0]), 4)
)


# ============================================================
# 15. METEOR
# ============================================================

reference_tokens = reference.lower().split()

generated_tokens = generated.lower().split()


meteor = meteor_score(

    [reference_tokens],

    generated_tokens
)


print("\n==========================================")
print("6. METEOR")
print("==========================================")


print(
    "Score:",
    round(meteor, 4)
)


# ============================================================
# 16. FINAL SUMMARY
# ============================================================

print("\n\n==========================================")
print("FINAL LLM AUTO EVALUATION")
print("==========================================")


print(
    "Exact Match         :",
    exact_score
)


print(
    "BLEU                :",
    round(bleu_score, 4)
)


print(
    "ROUGE-1 F1          :",
    round(
        rouge_scores["rouge1"].fmeasure,
        4
    )
)


print(
    "ROUGE-2 F1          :",
    round(
        rouge_scores["rouge2"].fmeasure,
        4
    )
)


print(
    "ROUGE-L F1          :",
    round(
        rouge_scores["rougeL"].fmeasure,
        4
    )
)


print(
    "Semantic Similarity :",
    round(
        float(semantic_score),
        4
    )
)


print(
    "BERTScore F1        :",
    round(
        float(F1[0]),
        4
    )
)


print(
    "METEOR              :",
    round(
        meteor,
        4
    )
)