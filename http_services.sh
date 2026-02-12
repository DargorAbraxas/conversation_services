#!/usr/bin/env bash

set -e

mkdir -p http_pids http_logs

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
  " > http_logs/$name.log 2>&1 &

  echo $! > http_pids/$name.pid
  echo "Started $name on $!"

}

#-------------------------------------------------------------------------------------------------
#------------ name ---- directory -------------------- virtualenv --- entry file -----port cuda device
start_service whisper   microservices/transcribe       transcribe     http_transcribe 8376
start_service llms      microservices/llm_generation   llm_generation other_llm       8692 1
start_service voice_gen microservices/voice_generation f5_inference   http_generate   8293 0
