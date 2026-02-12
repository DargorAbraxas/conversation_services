from fastapi import FastAPI, WebSocket
import numpy as np
import wave
import httpx
import uuid
import websockets

app = FastAPI()

SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2  # int16

@app.websocket("/ws")
async def ws_record(ws: WebSocket):
    await ws.accept()
    audio_chunks = []

    async with httpx.AsyncClient() as client:
        try:
            while True:
                msg = await ws.receive()

                if "bytes" in msg:
                    audio_chunks.append(msg["bytes"])

                elif "text" in msg:
                    if msg["text"] == "STOP":
                        if audio_chunks:
                            audio_file = f"input_recordings/recording_{uuid.uuid4()}.wav" # Directory to save the audio received from the client
                            save_wav(audio_file, audio_chunks)
                            audio_chunks.clear()

                            print(f"Recording stopped, saved {audio_file}")


                            # Call Whisper
                            whisper_response = await client.post(
                                "http://0.0.0.0:8001/transcribe",
                                params={"filename": audio_file}
                            )

                            transcript = whisper_response.json()["text"]
                            await ws.send_text(f"TRANSCRIPT:{transcript}")

                            # Call vLLM
                            vllm_response = await client.post(
                                "http://0.0.0.0:8002/generate",
                                params={"prompt": transcript}
                            )
                            llm_response = vllm_response.json()["text"]
                            await ws.send_text(f"RESPONSE:{llm_response}")

                            # Call the audio part
                            TTS_SERVER_URL = "ws://0.0.0.0:8003/tts"
                            async with websockets.connect(TTS_SERVER_URL) as tts_ws:
                                await tts_ws.send(llm_response)

                                # Step 4: Receive audio chunks from the TTS service and immediately send them to the client
                                while True:
                                    # audio_data is a filename for now
                                    audio_data = await tts_ws.recv()  # Receive audio chunk from TTS
                                    if audio_data == "DONE":
                                        break
                                    with wave.open(audio_data, "rb") as wf:
                                        print("SERVER SR:", wf.getframerate()) # 24000
                                        frames_per_chunk = 320  # 20 ms
                                        data = wf.readframes(frames_per_chunk)
                                        while data:
                                            await ws.send_bytes(data)   # send binary chunk
                                            data = wf.readframes(frames_per_chunk)
                                await ws.send_text("AUDIO_END")
        except Exception:
            pass

async def get_tts_audio(llm_response: str):
    WS_URL = "ws://0.0.0.0:8003/tts"
    async with websockets.connect(WS_URL) as tts_ws:
        await tts_ws.send(llm_response)

        while True:
            audio_data = await tts_ws.recv()

def save_wav(filename, chunks):
    audio = b"".join(chunks)

    # Sanity check - received audio duration
    # num_samples = len(audio) // (CHANNELS * SAMPLE_WIDTH)
    # duration = num_samples / SAMPLE_RATE
    # print("Duration (sec):", duration)

    with wave.open(filename, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(SAMPLE_WIDTH)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio)

    print(f"Saved {filename}")
