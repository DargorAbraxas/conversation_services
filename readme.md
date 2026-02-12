There are 2 functions in this directory. One is the http microservices running alongside the web interface program, and the other is the gateway API provided to work directly, without the need of the web interface.

# HTTP services (Web interface)
There are 3 microservices that can work independently. The orchestrator (controller) is the separate web interface, which calls them in sequence. The actual microservices are endpoints running in a port, using `uvicorn` and `FastAPI`. Each service should be run with its own virtualenv to avoid dependencies issues.


## Transcription
`http_transcribe.py` creates the server. The script uses `FasterWhisper` as backbone. By default, the model `large-v3` is used, but other models can be used, although the change should be done manually.

When the server loads, `FasterWhisper` transcribes a dummy audio file to warmup and load the model.

### Generate a transcription

Receives the filename of an audio file and generates the corresponding transcription.

#### Request

```json
POST /transcribe
```


#### Request body
```json
{
    "filename": "/home/ubuntu/voice_server_video/microservices/input_recordings/init_hack.wav"
}
```

#### Response -- 200 OK
```json
{
    "text": "Hello."
}
```


## LLM generation
`other_llm.py` creates the server. The script loads 2 models: the base, unmodified one (labelled `model_base`); and the fine-tuned one (labelled `model_mod`). Both models were quantized using `GPTQModel`. 

The `ModelManager` class load both models. The `load` function gets the model_name key as input and makes that model active. `_unload` makes the model unactive and collects trash. `generate` gets in the messages list and the generation params as input, and returns the LLM response string.

### Load a model

Receives the filename of an audio file and generates the corresponding transcription.

#### Request

```json
POST /load
```

#### Request body
```json
{
    "model_name": "model_base"
}
```

#### Response -- 200 OK
```json
{
    "status": "loaded",
    "model": "model_base"
}
```

### Load a model

Uses the loaded model to generate a response. This function also keeps the conversation history. Change `history_len` to include more or less previous messages. Currently, it has a memory of 5 user+assistant responses.

#### Request

```json
POST /generate
```

#### Request body
```json
{
    "prompt": "Hello",
    "max_new_tokens": 128
}
```

#### Response -- 200 OK
```json
{
    "text": "Hello, how are you doing today?"
}
```


## Voice generation
`http_generate.py` creates the server. The script uses `F5-tts` as a backbone, loading fine-tuned models to resemble a specific character's voice.

Launching the server loads the `F5` model, the `vocos` vocoder, and generates a first audio file as warmup (not saved).

### Generate audio

Receives the string to be converted into audio and returns a byte array with `wav` audio data. Note that this are the raw bytes, this endpoint do not save an audio file.

#### Request

```json
POST /tts
```

#### Request body
```json
{
    "sentence": "Hello, how are you doing today?"
}
```

#### Response -- 200 OK
```
- Content-Type: audio/wav
- Body: Binary WAV audio data (raw bytes).
```

## Running the scripts

There is a bash script for running the services, and another one for stopping them. The voice generation script requires `CUDA 12.6`, which is installed in the corresponding virtual environment but requires to be exported manually. Before running the script, run the command (you can copy & paste): `export LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64:home/ubuntu/.pyenv/versions/f5_inference/lib/python3.10/site-packages/nvidia/cublas/lib:/home/ubuntu/.pyenv/versions/f5_inference/lib/python3.10/site-packages/nvidia/cudnn/lib`


After exporting the variable, you should run `http_services.sh`. This will

- Assign each service the correct GPU
- Activate the correct virtual environment for each service
- Launch each service using `uvicorn`, each in a different specific port
- Create the folder `http_pids`, where the PIDs for each service is stores
- Create the folder `http_logs`, where the logs for each service are stored

You can look at the individual logs to ensure the services are already up and working

## Stopping the services

Running `stop_http.sh` will stop the services. This script reads the PIDs saved in `http_pids` and kills the processes.

## Notes

If after stopping the services there is an issue related to the port being used when starting them again, check if there was any issue stopping them. You can do so by using `lsof -i :<PORT>`. If something shows as being running in the port, kill the process manually using the specific PID.


# TL;DR

For running (copy & paste safe):
- `export LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64:home/ubuntu/.pyenv/versions/f5_inference/lib/python3.10/site-packages/nvidia/cublas/lib:/home/ubuntu/.pyenv/versions/f5_inference/lib/python3.10/site-packages/nvidia/cudnn/lib`
- `bash http_services.sh`

For stopping:
- `bash stop_http.sh`
