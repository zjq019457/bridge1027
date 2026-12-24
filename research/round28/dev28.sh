#!/bin/bash
export PATH=/root/miniconda3/bin:$PATH BP_ROOT=/root/autodl-tmp PROCS=9
RES=/root/autodl-tmp/bridge1027/research; W=$RES/round28; cd $RES; L=logs/progress_dev28.txt
log(){ echo "[$(date +%H:%M:%S)] $*" >> $L; }
M=/root/autodl-tmp/models
export BGE_PATH=$M/models/BAAI--bge-small-en-v1.5/snapshots/master RR_PATH=$M/models/BAAI--bge-reranker-v2-m3/snapshots/master
log "dev start $BGE_PATH $RR_PATH"
if [ ! -f $W/cache/rrdev_sent.jsonl ]; then python round28/dev28.py rr > logs/dev28_rr.log 2>&1 || { log "RR FAILED"; exit 1; }; fi; log "rr done"
Q=$(cat logs/p_q7); LL=$(cat logs/p_l8)
(BP_ENC=rr BP_TOK=$RES/data/tok/qwen python round28/dev28.py pack $W/dev_q7 > logs/dev28_pq.log 2>&1 && BP_ENC=rr BP_TOK=$LL python round28/dev28.py pack $W/dev_llama > logs/dev28_pl.log 2>&1 || log "PACK FAILED"; log "pack done") & PK=$!
mkdir -p $W/dev_q7/out $W/dev_llama/out
python gen_stream2.py $Q $W/dev_q7 0.9 > logs/dev28_gq.log 2>&1 || log "GEN FAILED q7"; log "q7 $(ls $W/dev_q7/preds/*.preds.jsonl | wc -l)/18"
python gen_stream2.py $LL $W/dev_llama 0.9 > logs/dev28_gl.log 2>&1 || log "GEN FAILED llama"; log "llama $(ls $W/dev_llama/preds/*.preds.jsonl | wc -l)/18"
python round28/dev28.py report $W/dev_q7 $W/dev_llama > $W/results_dev28.txt 2>&1; sync; log DEV_DONE
