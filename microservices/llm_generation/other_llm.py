import asyncio
import torch
import torch.distributed as dist
import re
import gc

from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM

class ModelManager:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.model_name = None
        self.lock = asyncio.Lock()

        # Load models & tokenizers at startup
        self.tokenizer_options = {
            "model_base": AutoTokenizer.from_pretrained("models/base_llama_hf"),
            "model_mod": AutoTokenizer.from_pretrained("models/modified_llama_hf")
        }
        
        self.model_options = {
            "model_base": AutoModelForCausalLM.from_pretrained(
                "models/base_llama_hf",
                device_map="cuda"
            ),
            "model_mod": AutoModelForCausalLM.from_pretrained(
                "models/modified_llama_hf",
                device_map="cuda"
        )}
        
        
    async def load(self, model_name: str):
        async with self.lock:
            if self.model_name == model_name:
                return
            
            await self._unload()
            self.tokenizer = self.tokenizer_options[model_name]
            
            if not self.tokenizer.pad_token: 
                self.tokenizer.pad_token = self.tokenizer.eos_token

            self.model = self.model_options[model_name]
            
            self.model.eval()
            self.model_name = model_name

    async def _unload(self):
        self.model = None
        self.tokenizer = None
        self.model_name = None
        
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.ipc_collect()

    async def generate(self, messages, **gen_kwargs):
        torch.manual_seed(torch.seed()) # Important: After quantization, a new seed is needed
        async with self.lock:
            if self.model is None:
                raise RuntimeError("No model loaded")

            inputs = self.tokenizer.apply_chat_template(
                conversation=messages,
                add_generation_prompt=True,
                return_tensors="pt"
            ).to(self.model.device)            

            with torch.no_grad():
                out = self.model.generate(
                    inputs,
                    temperature=0.8,
                    top_k=100,
                    **gen_kwargs
                )
            
        return self.tokenizer.decode(out[0][len(inputs[0]):], skip_special_tokens=True)

#############
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.manager = ModelManager()
    app.state.conversation_history = []
    app.state.current_model = None

    print("Model ready")
    yield
    shutdown()
    print("Shutdown")

app = FastAPI(lifespan=lifespan)

class LoadRequest(BaseModel):
    model_name: str

class GenerationRequest(BaseModel):
    prompt: str
    max_new_tokens: int

@app.post("/load")
async def load_model(req: LoadRequest):
    model_name = req.model_name

    if app.state.current_model == model_name:
        return
    
    app.state.current_model = model_name
    app.state.conversation_history = []
    print("entering load")
    await app.state.manager.load(model_name)

    # Generate only one token, warmup
    await app.state.manager.generate(
        [{"role": "system", "content": "Hello"}],
        max_new_tokens=1
    )

    return {"status": "loaded", "model": model_name}

@app.post("/generate")
async def generate(req: GenerationRequest):
    character = "Famous person" # <--- Set the persona here for more consistency

    history_len = 5 # Only for memory. Turns will be history + current
    # Insert system prompt
    if len(app.state.conversation_history) == 0 or len(app.state.conversation_history) == history_len * 2:
        app.state.conversation_history.insert(
            0,
            {"role": "system", "content": f"You are {character}. Do not provide an action description. Answer always in no more than 3 sentences."}
        )

    app.state.conversation_history.append(
        {"role": "user", "content": req.prompt}
    )

    # Generate
    output = await app.state.manager.generate(
        app.state.conversation_history,
        do_sample=True,
        max_new_tokens=req.max_new_tokens
    )

    filtered_text = re.sub(r'\.{2,}\s*', ', ', output.strip())

    app.state.conversation_history.append(
        {"role": "assistant", "content": filtered_text}
    )

    app.state.conversation_history = app.state.conversation_history[-history_len * 2:]

    return {"text": filtered_text}

def shutdown():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()

