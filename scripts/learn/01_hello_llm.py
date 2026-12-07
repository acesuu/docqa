"""The SMALLEST possible LLM call. Everything in app/llm/ is this + safety features.

Run:  python -m uv run python scripts/learn/01_hello_llm.py
Try:  change the question, or the system message, and run again.
"""

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # read the keys from the .env file

# 1. Connect to Groq (it uses the same "language" as OpenAI, just a different address)
client = OpenAI(
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1",
)

# 2. Ask a question. "messages" is the conversation so far.
response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[
        {"role": "system", "content": "You are a friendly teacher. Answer in one sentence."},
        {"role": "user", "content": "What is a vector database?"},
    ],
)

# 3. Read the answer and how many tokens (words-pieces) it cost
print("ANSWER:", response.choices[0].message.content)
print("TOKENS IN:", response.usage.prompt_tokens, "| TOKENS OUT:", response.usage.completion_tokens)
