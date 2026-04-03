from celery import Celery
import requests
import os
import json
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

app = Celery('tasks', broker='memory://', backend='cache+memory://')

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

@app.task
def process_audio_task(audio_url: str) -> dict:
    response = requests.get(audio_url)
    with open("temp_audio.mp3", "wb") as f:
        f.write(response.content)

    with open("temp_audio.mp3", "rb") as f:
        transcript = groq_client.audio.transcriptions.create(
            model="whisper-large-v3",
            file=f
        )

    original_text = transcript.text
    english_text = translate_to_english(original_text)
    analysis = analyze_with_groq(english_text)

    return {
        "original_transcript": original_text,
        "english_transcript": english_text,
        "analysis": analysis
    }

def translate_to_english(text: str) -> str:
    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{
            "role": "user",
            "content": f"Translate this Hindi/Tamil/Hinglish/Tanglish text to English. Return ONLY the translated text:\n\n{text}"
        }],
        temperature=0,
        max_tokens=2000
    )
    return response.choices[0].message.content

def analyze_with_groq(transcript: str) -> dict:
    prompt = """You are a call center analyst for an Indian EdTech company.
Analyze this call transcript carefully and return ONLY a valid JSON object.

Transcript:
""" + transcript + """

Instructions:
- summary: Write 2-3 sentences about what the call was about
- sop_validation: Check if agent followed these steps: greeting, introduced company, explained course/product, discussed pricing, discussed payment options, asked for decision, proper closing
- payment_preferences: Count how many times each payment type was mentioned (EMI, Full Payment, Partial Payment, Down Payment)
- rejection_reasons: List any reasons the customer gave for not buying
- keywords: List 5-10 important words from the call

Return this exact JSON:
{
  "summary": "summary here",
  "sop_validation": {
    "compliant": true or false,
    "missing_steps": ["step1", "step2"],
    "score": 0 to 100
  },
  "analytics": {
    "payment_preferences": {
      "EMI": 0,
      "Full Payment": 0,
      "Partial Payment": 0,
      "Down Payment": 0
    },
    "rejection_reasons": []
  },
  "keywords": ["word1", "word2"]
}"""

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=1000
    )

    text = response.choices[0].message.content
    text = text.replace("```json", "").replace("```", "").strip()
    return json.loads(text)