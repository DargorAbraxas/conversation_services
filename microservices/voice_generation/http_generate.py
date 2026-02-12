from fastapi import FastAPI, Response
from f5_tts.model import DiT
from f5_tts.infer.utils_infer import (
    load_model,
    load_vocoder,
    infer_process
)

import soundfile as sf
import re

import io
import asyncio

from contextlib import asynccontextmanager
from pydantic import BaseModel

def split_sentences(text: str):
    # naive sentence splitter
    filtered_text = re.sub(r'\.{2,}\s*', '. ', text)
    return re.split(r'(?<=[.!?])\s+', filtered_text)

def generate(model, vocoder, sentence="Default sentence to convert to audio."):
    ref_audio = "path/to/wave.wav"
    ref_text = "Transcription of the wave.wav file."

    audio_segment, final_sample_rate, _spectrogram = infer_process(
        ref_audio,
        ref_text,
        sentence,
        model,
        vocoder
    )

    return audio_segment, final_sample_rate

@asynccontextmanager
async def lifespan(app: FastAPI):
    architecture = {
        "dim": 1024,
        "depth": 22,
        "heads": 16,
        "ff_mult": 2,
        "text_dim": 512,
        "conv_layers": 4
    }
    ckpt_path = "<path/to/finetuned_model>" ## Your model

    app.state.f5_model = load_model(DiT, architecture, ckpt_path)
    app.state.vocoder = load_vocoder(vocoder_name="vocos", is_local=True, local_path="<path/to/vocos>") ## Vocos model

    generate(app.state.f5_model, app.state.vocoder)

    print("Model ready")
    yield
    print("Shutdown")

app = FastAPI(lifespan=lifespan)

class GenerationRequest(BaseModel):
    sentence: str

@app.post("/tts")
async def tts(data: GenerationRequest):
    audio_response, sample_rate = await asyncio.to_thread(generate, app.state.f5_model, app.state.vocoder, data.sentence)

    buffer = io.BytesIO()
    sf.write(buffer, audio_response, sample_rate, format="WAV")
    buffer.seek(0)

    return Response(buffer.read(), media_type="audio/wav")

