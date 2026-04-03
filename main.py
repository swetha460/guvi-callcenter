from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
from dotenv import load_dotenv
from tasks import process_audio_task, translate_to_english, analyze_with_groq
import requests
from groq import Groq
import json

load_dotenv()

app = FastAPI(
    title="Call Center Analytics API",
    description="Analyzes Hindi and Tamil call center recordings",
    version="1.0.0"
)

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

class AudioRequest(BaseModel):
    audio_url: str

def transcribe_audio(audio_url: str) -> str:
    response = requests.get(audio_url)
    with open("temp_audio.mp3", "wb") as f:
        f.write(response.content)
    with open("temp_audio.mp3", "rb") as f:
        transcript = groq_client.audio.transcriptions.create(
            model="whisper-large-v3",
            file=f
        )
    return transcript.text

@app.post("/analyze")
def analyze_call(request: AudioRequest):
    try:
        result = process_audio_task(request.audio_url)
        return {
            "transcript": result["original_transcript"],
            "english_transcript": result["english_transcript"],
            "summary": result["analysis"]["summary"],
            "sop_validation": result["analysis"]["sop_validation"],
            "analytics": result["analysis"]["analytics"],
            "keywords": result["analysis"]["keywords"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/transcript")
def get_transcript(request: AudioRequest):
    try:
        transcript = transcribe_audio(request.audio_url)
        english = translate_to_english(transcript)
        return {
            "original_transcript": transcript,
            "english_transcript": english
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def root():
    return {
        "message": "Call Center Analytics API is running!",
        "endpoints": {
            "analyze": "/analyze - Full analysis of call recording",
            "transcript": "/transcript - Get transcript only",
            "docs": "/docs - API documentation"
        }
    }

import uvicorn

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
