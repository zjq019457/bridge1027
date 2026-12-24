#!/bin/bash
# Round 28 on one A100-40GB.  Stage 1: Qwen2.5-7B and Llama-3.1-8B (default).  Stage 2: bash run28.sh stage2 -> 14B, 32B-AWQ.
# exp A: chunk packing vs DedupPack at equal padding (0/8/16/32/64, plus stride 64 pad 16), BGE-small, 1,024 tokens.
# exp B: reranker + non-overlapping / sentence chunks, 512/1,024/2,048.  Anchors re-run here: BGE-small and reranker, chunks and DedupPack.
export PATH=/root/miniconda3/bin:$PATH BP_ROOT=/root/autodl-tmp HF_ENDPOINT=https://hf-mirror.com
R=/root/autodl-tmp; RES=$R/bridge1027/research; W=$RES/round28; cd $RES; mkdir -p logs $W/cache
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a logs/progress28.txt; }
ms1(){ /root/miniconda3/bin/python -c "from modelscope import snapshot_download as d; print('DONE', d('$1', cache_dir='$R/models', ignore_file_pattern=['original/*','*.pth','onnx/*']))" 2>&1 | tee logs/dl_$(basename $1).log | grep '^DONE' | awk '{print $2}'; }
ms(){ local o i; for i in 1 2 3 4 5 6; do o=$(ms1 $1); [ -n "$o" ] && { echo "$o"; return; }; echo "[$(date +%H:%M:%S)] download retry $i $1" >> logs/progress28.txt; sleep 20; done; }
T=qasper,multifieldqa_en,hotpotqa,2wikimqa,musique,narrativeqa
export PROCS=9  # the container has a 10-core quota although nproc says 80
PADS=""; for r in 0 8 16 32 64; do PADS="$PADS pad:chunk:$r:32:1024 pad:dedup:$r:32:1024"; done; PADS="$PADS pad:chunk:16:64:1024 pad:dedup:16:64:1024"
RR=""; for u in nonoverlap sent; do for b in 512 1024 2048; do RR="$RR rr:$u:$b"; done; done
pack(){  # tag tokdir
  BP_TOK=$2 python $W/pack28.py $W/$1 $RR $PADS >> logs/pack28_$1.log 2>&1 || { log "PACK FAILED $1"; exit 1; }
  for b in 512 1024 2048; do
    (cd $W/$1 && mkdir -p tmp && cd tmp && BP_ENC=rr BP_TOK=$2 python ../../../evalcov.py bge_chunk $T 100000 budget=$b && BP_ENC=rr BP_TOK=$2 python ../../../evalcov.py lex_rep $T 100000 seed_mode=1 sent=1 budget=$b
     for x in out/*.jsonl; do mv "$x" "../out/rr_$(basename $x)"; done) >> logs/pack28_$1.log 2>&1
  done; touch $W/$1/PACK_DONE; log "packed $1: $(ls $W/$1/out | grep -c jsonl)"; }
gen(){ log "gen $1 start"; CUDA_VISIBLE_DEVICES=0 python gen_stream2.py $2 $W/$1 0.9 > logs/s28_$1.log 2>&1; log "gen $1 done: $(ls $W/$1/preds | grep -c 'preds.jsonl$')/$(ls $W/$1/out | grep -c jsonl)"; }
if [ "$1" != stage2 ]; then
  log "stage1 start"; rm -f logs/p_q7 logs/p_l8
  export BGE_PATH=$(ms BAAI/bge-small-en-v1.5) RR_PATH=$(ms BAAI/bge-reranker-v2-m3)
  [ -n "$BGE_PATH" ] && [ -n "$RR_PATH" ] || { log "encoder download failed"; exit 1; }
  (ms Qwen/Qwen2.5-7B-Instruct > logs/p_q7; ms LLM-Research/Meta-Llama-3.1-8B-Instruct > logs/p_l8) &
  DL=$!
  for u in nonoverlap sent; do [ -f $W/cache/rr_$u.jsonl ] || python $W/rr28.py $u >> logs/rr28.log 2>&1; done
  [ -f cache/rr_test.jsonl ] || python extbase.py rerank >> logs/rr28.log 2>&1
  log "reranker scores: $(wc -l < $W/cache/rr_nonoverlap.jsonl) $(wc -l < $W/cache/rr_sent.jsonl) $(wc -l < cache/rr_test.jsonl)"
  (pack q7 $RES/data/tok/qwen; until [ -s logs/p_l8 ]; do sleep 10; done; pack llama $(cat logs/p_l8)) & PK=$!
  mkdir -p $W/q7/out $W/llama/out
  until [ -s logs/p_q7 ]; do kill -0 $DL 2>/dev/null || { log "7B download failed"; exit 1; }; sleep 10; done
  gen q7 $(cat logs/p_q7)
  until [ -s logs/p_l8 ]; do kill -0 $DL 2>/dev/null || { log "Llama download failed"; exit 1; }; sleep 10; done
  gen llama $(cat logs/p_l8); wait $PK; python $W/analyse28.py > $W/results28.txt 2>&1; sync; log STAGE1_DONE
else
  log "stage2 start"
  mkdir -p $W/q14 $W/q32/out; ln -sfn ../q7/out $W/q14/out; ln -sf $W/q7/out/rr_*.jsonl $W/q32/out/; touch $W/q14/PACK_DONE $W/q32/PACK_DONE  # 32B: reranker rows only
  Q14=$(ms Qwen/Qwen2.5-14B-Instruct); (ms Qwen/Qwen2.5-32B-Instruct-AWQ > logs/p_q32) & DL=$!
  gen q14 $Q14; wait $DL; gen q32 $(cat logs/p_q32); log STAGE2_DONE
fi
