#!/usr/bin/env bash

for pidfile in http_pids/*.pid; do
  pid=$(cat "$pidfile")
  echo "Stopping process $pid"
  kill -TERM "$pid"
done
