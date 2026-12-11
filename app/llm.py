from dotenv import load_dotenv
from google import genai
from google.genai import types, errors

load_dotenv()
client = genai.Client()

MODELS = [
    "models/gemini-3.5-flash-lite",
    "models/gemini-3.1-flash-lite",
    "models/gemini-3.5-flash",
]

def ask(prompt: str, system: str) -> str:
    for model in MODELS:
        try:
            r = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    temperature=0,
                    response_mime_type="application/json",
                ),
            )
            return r.text
        except (errors.ServerError, errors.ClientError) as e:
            print(f"{model} failed ({e.code}), trying next...")
    raise RuntimeError("All models failed")