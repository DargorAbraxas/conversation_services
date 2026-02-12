from fastapi import FastAPI
from contextlib import asynccontextmanager
from faster_whisper import WhisperModel
from pydantic import BaseModel

class TranscriptionRequest(BaseModel):
    filename: str

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.whisper_model = WhisperModel(
        "large-v3",
        device="cuda",
        device_index=0,
        compute_type="float16"
    )
    init_file = "input_recordings/init_hack.wav" # Some short wav file for warm up
    _ = app.state.whisper_model.transcribe(init_file, language="en", condition_on_previous_text=False, initial_prompt="")
    yield

app = FastAPI(lifespan=lifespan)

@app.post("/transcribe")
async def transcribe(data: TranscriptionRequest):
    segments, _ = app.state.whisper_model.transcribe(data.filename, language="en", condition_on_previous_text=False, initial_prompt="")
    result = [segment.text for segment in segments][0]
    return {"text": result}
