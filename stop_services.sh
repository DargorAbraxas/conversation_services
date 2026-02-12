#!/usr/bin/env bash

for pidfile in pids/*.pid; do
  pid=$(cat "$pidfile")
  echo "Stopping process $pid"
  kill -TERM "$pid"
done


PID=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | grep VLLM | awk -F',' '{print $1}' | tr -d ' ')


if [ -z "$PID" ]; then
    echo "No VLLM GPU process found."
else
    kill -9 $PID
    echo "nvidia process killed"
fi