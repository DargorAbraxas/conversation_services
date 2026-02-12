import asyncio
import sounddevice as sd
import websockets
import numpy as np
from pynput import keyboard
import io, soundfile as sf

WS_URL = "ws://127.0.0.1:8000/ws"
SAMPLE_RATE = 16000
FRAME_SIZE = 320  # 20 ms
CHANNELS = 1

recording = False
was_recording = False

loop = asyncio.new_event_loop()
asyncio.set_event_loop(loop)

send_queue = asyncio.Queue()
recv_queue = asyncio.Queue()  # queue for incoming audio

recording_audio_queue = asyncio.Queue()  # buffer audio chunks for async sending


# --- Keyboard callbacks ---
def on_press(key):
    global recording
    if key == keyboard.Key.space:
        recording = True

def on_release(key):
    global recording
    if key == keyboard.Key.space:
        recording = False

# --- Audio input callback ---
def audio_input_callback(indata, frames, time, status):
    if status:
        print("Stream status:", status)
    if recording:
        # schedule a thread-safe put into the asyncio queue
        asyncio.run_coroutine_threadsafe(recording_audio_queue.put(indata.copy().tobytes()), loop)


# --- Audio output callback ---
def audio_output_callback(outdata, frames, time, status):
    if status:
        print("OutputStream status:", status)
    try:
        chunk = recv_queue.get_nowait()
        audio_np = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0

        if len(audio_np) < frames:
            audio_np = np.pad(audio_np, (0, frames - len(audio_np)))

        outdata[:len(audio_np)] = audio_np.reshape(-1, CHANNELS)
        if len(audio_np) < len(outdata):
            outdata[len(audio_np):] = 0  # pad with silence
    except asyncio.QueueEmpty:
        outdata[:] = 0

async def send_audio(ws):
    global was_recording, recording
    print("Hold SPACE to record")

    while True:
        # Send audio chunks from the queue
        try:
            chunk = await asyncio.wait_for(recording_audio_queue.get(), timeout=0.01)
            await ws.send(chunk)
        except asyncio.TimeoutError:
            pass  # no chunk this iteration

        # Detect transition: recording → stopped
        if was_recording and not recording:
            print("Recording stopped")
            await ws.send("STOP")
        was_recording = recording

# --- Receive messages from server ---
async def receive_messages(ws):
    async for msg in ws:
        # msg is str if server sends text, bytes if server sends audio
        if isinstance(msg, str):
            print("Server message:", msg)
        elif isinstance(msg, bytes):
            # if server streams audio back
            await recv_queue.put(msg)

# --- Main coroutine ---
async def main_ws():
    async with websockets.connect(WS_URL, max_size=None) as ws:
        send_task = asyncio.create_task(send_audio(ws))
        recv_task = asyncio.create_task(receive_messages(ws))

        await asyncio.gather(send_task, recv_task)

def main():
    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()

    mic_stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="int16",
        blocksize=FRAME_SIZE,
        callback=audio_input_callback
    )
    mic_stream.start()

    output_stream = sd.OutputStream(
        samplerate=24000,
        channels=1,
        dtype="float32",
        callback=audio_output_callback,
        blocksize=320,
    )
    output_stream.start()

    loop.run_until_complete(main_ws())

if __name__ == "__main__":
    asyncio.run(main())
