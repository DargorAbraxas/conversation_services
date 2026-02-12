#!/usr/bin/env bash

set -e

mkdir -p pids logs

start_service() {
  name=$1
  dir=$2
  env=$3
  entry_point=$4
  port=$5
  cuda=${6:-}   # optional

  nohup bash -c "
    cd $dir &&
    exec env ${cuda:+CUDA_VISIBLE_DEVICES=$cuda }PYENV_VERSION=$env pyenv exec python -m uvicorn $entry_point:app --host 0.0.0.0 --port $port
  " > logs/$name.log 2>&1 &

  echo $! > pids/$name.pid
  echo "Started $name on $!"

}

#-------------------------------------------------------------------------------------------------
#------------ name ---- directory -------------------- virtualenv --- entry file port cuda device
start_service voice_gen microservices/voice_generation f5_inference   generate   8003 0
start_service vllm      microservices/llm_generation   llm_generation generate   8002 1
start_service whisper   microservices/transcribe       transcribe     transcribe 8001
start_service gateway   microservices/gateway          gateway        server     8000
