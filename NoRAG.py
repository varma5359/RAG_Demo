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
what is the headquarters of Nareshit?
"""

response = client.chat.completions.create(
    model="llama-3.1-8b-instant",
    messages=[
        {
            "role": "user",
            "content": question
        }
    ]
)

print(response.choices[0].message.content)