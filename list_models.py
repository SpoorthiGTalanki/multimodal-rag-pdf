"""
Discover which Gemini models are available on this API key.
Run:  python list_models.py
"""
import os
from dotenv import load_dotenv
load_dotenv()

from google import genai

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

print("All models supporting generateContent:\n")
for m in client.models.list():
    actions = m.supported_actions or []
    if "generateContent" in actions:
        print(f"  {m.name}")
