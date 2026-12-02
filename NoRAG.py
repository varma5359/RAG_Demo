from groq import Groq
from dotenv import load_dotenv
import os

# Load .env file

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
client = Groq(
    api_key=groq_api_key
)

question = """
what iis the machine learning?
"""

response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[
        {
            "role": "user",
            "content": question
        }
    ],
    temperature=0
)


print(response.choices[0].message.content)