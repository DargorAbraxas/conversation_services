from fastapi import FastAPI, WebSocket
from f5_tts.model import DiT
from f5_tts.infer.utils_infer import (
    load_model,
    load_vocoder,
    infer_process
)

import soundfile as sf
from datetime import datetime
import re

import asyncio

from contextlib import asynccontextmanager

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

    output_name = f"~/voice_generation/output/recording_{datetime.now().strftime('%Y%m%d-%H%M%S')}.wav"
    with open(output_name, "wb") as f:
        sf.write(f.name, audio_segment, final_sample_rate)

    return output_name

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

@app.websocket("/tts")
async def tts(ws: WebSocket):
    await ws.accept()

    while True:
        llm_response = await ws.receive_text()

        sentences = split_sentences(llm_response)

        for sentence in sentences:
            sentence_file = await asyncio.to_thread(generate, app.state.f5_model, app.state.vocoder, sentence)
            await ws.send_text(f"{sentence_file}")

        await ws.send_text("DONE")
