from fastapi import FastAPI
import torch.distributed as dist
from vllm import LLM, SamplingParams
import re
import json
from datetime import datetime

from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.sampling_params = SamplingParams(
        temperature=0.7,
        max_tokens=512
    )

    app.state.llm_model = LLM(
        model="llm_models/4bit_model",
        tensor_parallel_size=1
    )

    app.state.conversation_history = []

    print("Model ready")
    yield
    print("Shutdown")

app = FastAPI(lifespan=lifespan)

@app.post("/generate")
async def generate(prompt: str):
    character = "Famous person" # <--- Set the persona here for more consistency
    
    tokenizer = app.state.llm_model.get_tokenizer()
    history_len = 4 # Only for memory. Turns will be history + current

    # Insert system prompt
    if len(app.state.conversation_history) == 0 or len(app.state.conversation_history) == history_len * 2:
        app.state.conversation_history.insert(
            0,
            {"role": "system", "content": f"You are {character}. Do not provide an action description. Answer in a short, concise way."}
        )

    app.state.conversation_history.append(
        {"role": "user", "content": "Answer in 3 sentences. " + prompt}
    )

    save_line(prompt) ##

    prompt = tokenizer.apply_chat_template(
        app.state.conversation_history,
        tokenize=False,
        add_generation_prompt=True
    )

    outputs = app.state.llm_model.generate([prompt], app.state.sampling_params)
    filtered_text = re.sub(r'\.{2,}\s*', ', ', outputs[0].outputs[0].text.strip())

    save_ur(filtered_text)
    save_line(filtered_text) ##

    app.state.conversation_history.append(
        {"role": "assistant", "content": filtered_text}
    )

    app.state.conversation_history = app.state.conversation_history[-history_len * 2:]

    return {"text": filtered_text}

def shutdown():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()    

def save_line(line): # For debugging purposes: Log responses into a file
    with open("microservices/llm_generation/llm_history.txt", "a") as f:
        f.write(f"{line}\n")

# File to sync with UR robot motion
def save_ur(text):
    data = {
        "timestamp": datetime.now().strftime("%Y-%m-%d-%H:%M:%S"),
        "text": text
    }
    filename = "~/ur_movement/output.json"
    with open(filename, "w") as f:
        json.dump(data, f, indent=2)
