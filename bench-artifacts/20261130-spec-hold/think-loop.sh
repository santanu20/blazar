#!/bin/bash
# Sustained thinking traffic: forces ngram speculation collapse windows for the spec governor.
END=$((SECONDS + 1800))
N=0
while [ $SECONDS -lt $END ]; do
  curl -s --max-time 100 http://127.0.0.1:8907/api/chat \
    -d '{"model":"qwen3.5:9b:q4_k_m","messages":[{"role":"user","content":"Reason step by step about why the sky is blue, then answer in one sentence."}],"stream":false,"think":true,"options":{"num_predict":768,"temperature":0.2}}' \
    -o /dev/null -w "%{http_code} %{time_total}s\n"
  N=$((N+1))
  sleep 8
done
echo "done requests=$N"
