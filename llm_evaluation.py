from groq import Groq
from dotenv import load_dotenv
import os
import json


# ============================================================
# 1. LOAD API KEY
# ============================================================

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")

client = Groq(
    api_key=groq_api_key
)


# ============================================================
# 2. GENERATION MODEL
# ============================================================

MODEL = "openai/gpt-oss-20b"


# ============================================================
# 3. QUESTION
# ============================================================

question = "What is RAG in Generative AI?"


# ============================================================
# 4. GENERATE ANSWER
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

generated_answer = response.choices[0].message.content


print("\n==============================")
print("QUESTION")
print("==============================")
print(question)

print("\n==============================")
print("GENERATED ANSWER")
print("==============================")
print(generated_answer)


# ============================================================
# 5. REFERENCE ANSWER
# ============================================================

reference_answer = """
RAG stands for Retrieval-Augmented Generation.
It retrieves relevant information from an external
knowledge source and provides that information to an
LLM so the LLM can generate a more grounded answer.
"""


# ============================================================
# 6. LLM-AS-A-JUDGE
# ============================================================

evaluation_prompt = f"""
You are an expert evaluator for Large Language Models.

Evaluate the generated answer using the following criteria.

1. Correctness:
   Is the answer factually correct?

2. Relevance:
   Does the answer directly answer the question?

3. Coherence:
   Is the answer clear, logical and well organized?

4. Completeness:
   Does the answer contain the important information
   needed to answer the question?

5. Helpfulness:
   Is the answer useful to the user?

Give each score from 1 to 5.

1 = Very Poor
2 = Poor
3 = Average
4 = Good
5 = Excellent

Question:
{question}

Reference Answer:
{reference_answer}

Generated Answer:
{generated_answer}

Return ONLY valid JSON:

{{
    "correctness": {{
        "score": 1,
        "reason": "..."
    }},
    "relevance": {{
        "score": 1,
        "reason": "..."
    }},
    "coherence": {{
        "score": 1,
        "reason": "..."
    }},
    "completeness": {{
        "score": 1,
        "reason": "..."
    }},
    "helpfulness": {{
        "score": 1,
        "reason": "..."
    }}
}}
"""


# ============================================================
# 7. JUDGE MODEL
# ============================================================

judge_response = client.chat.completions.create(
    model=MODEL,
    messages=[
        {
            "role": "system",
            "content": "You are a strict and fair LLM evaluator."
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
# 8. PARSE RESULT
# ============================================================

evaluation_result = json.loads(
    judge_response.choices[0].message.content
)


# ============================================================
# 9. DISPLAY EVALUATION
# ============================================================

print("\n==============================")
print("LLM EVALUATION")
print("==============================")

for metric, result in evaluation_result.items():

    print(f"\n{metric.upper()}")
    print("Score :", result["score"], "/ 5")
    print("Reason:", result["reason"])