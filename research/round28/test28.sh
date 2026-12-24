#!/bin/bash
export PATH=/root/miniconda3/bin:$PATH BP_ROOT=/root/autodl-tmp
RES=/root/autodl-tmp/bridge1027/research; W=$RES/round28; cd $RES; P=logs/progress_test28.txt; Q=$(cat logs/p_q7); LL=$(cat logs/p_l8)
log(){ echo "[$(date +%H:%M:%S)] $*" >> $P; }
log "test start"
if [ ! -f cache/bgesent_test.jsonl ]; then BGE_PATH=/root/autodl-tmp/models/models/BAAI--bge-small-en-v1.5/snapshots/master python sentchunk.py embed test > logs/test28_embed.log 2>&1; grep -q SENT_EMBED_DONE logs/test28_embed.log || { rm -f cache/bgesent_test.jsonl; log "EMBED FAILED"; exit 1; }; fi; log "embed done"
pk(){ d=$W/$1; mkdir -p $d/out $d/tmp; pids=""
  for b in 512 1024 2048; do (BP_TOK=$2 python sentchunk.py pack test $2 $b $d/tmp/s$b && [ $(wc -l < $d/tmp/s$b) = 1150 ] && mv $d/tmp/s$b "$d/out/sentchunk_budget=$b.jsonl") & pids="$pids $!"; done
  PROCS=6 BP_TOK=$2 python round28/test28.py $d || return 1; for x in $pids; do wait $x || return 1; done; touch $d/PACK_DONE; }
(pk test_q7 $RES/data/tok/qwen && pk test_llama $LL && log "pack done" || { log "PACK FAILED"; touch $W/test_q7/PACK_DONE $W/test_llama/PACK_DONE; }) > logs/test28_pack.log 2>&1 &
mkdir -p $W/test_q7/out $W/test_llama/out
python gen_stream2.py $Q $W/test_q7 0.9 > logs/test28_gq.log 2>&1 || log "GEN FAILED q7"; log "q7 $(ls $W/test_q7/preds/*.preds.jsonl | wc -l)/6"
python gen_stream2.py $LL $W/test_llama 0.9 > logs/test28_gl.log 2>&1 || log "GEN FAILED llama"; log "llama $(ls $W/test_llama/preds/*.preds.jsonl | wc -l)/6"
sync; log TEST_DONE
