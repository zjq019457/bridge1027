#!/bin/bash
# Round 25b, queued after run25: cost-benefit greedy packing (density_pack, 3 budgets), cumulative ablation from chunk
# packing to DedupPack (BGE-small ranking, 1,024),
# on Qwen2.5-7B and Llama-3.1-8B.  Packing runs on CPU while run25 generates.
export PATH=/root/miniconda3/bin:$PATH BP_ROOT=/root/autodl-tmp
R=/root/autodl-tmp; RES=$R/bridge1027/research; W=$RES/round25; cd $RES
T=qasper,multifieldqa_en,hotpotqa,2wikimqa,musique,narrativeqa
QT=$RES/data/tok/qwen
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a logs/progress25.txt; }
mpath(){ grep "^DONE $1 " $R/logs/dl.log | awk '{print $3}'; }
until grep -q "^DONE LLM-Research/Meta-Llama-3.1-8B-Instruct " $R/logs/dl.log; do sleep 60; done
Q7=$(mpath Qwen/Qwen2.5-7B-Instruct); LM=$(mpath LLM-Research/Meta-Llama-3.1-8B-Instruct)
packx(){  # dir tokdir
  local d=$1 tk=$2; mkdir -p $d/out
  for B in 512 1024 2048; do ls $d/out/density_pack*budget=${B}_* >/dev/null 2>&1 || (cd $d && BP_TOK=$tk python ../../evalcov.py density_pack $T 100000 seed_mode=1 sent=1 budget=$B); done
  for c in "sent=0 merge=0 docorder=0" "sent=0 merge=1 docorder=0" "sent=0 merge=1 docorder=1" "sent=1 merge=1 docorder=1"; do
    (cd $d && BP_TOK=$tk python ../../evalcov.py final_abl $T 100000 seed_mode=1 $c backfill=1 budget=1024); done
  (cd $d && BP_TOK=$tk python ../../evalcov.py bge_chunk $T 100000 budget=1024)
  touch $d/PACK_DONE; log "packed $d: $(ls $d/out | wc -l) traces"
}
log "run25b: packing extras"
packx $W/x_q7 $QT > logs/pack25b_q.log 2>&1
packx $W/x_llama $LM > logs/pack25b_l.log 2>&1
until grep -q ALL25_DONE logs/progress25.txt; do sleep 60; done
log "gen x_q7: $(ls $W/x_q7/out | wc -l) traces"
CUDA_VISIBLE_DEVICES=0 python gen_stream2.py $Q7 $W/x_q7 0.9 > logs/s25_x_q7.log 2>&1; log "gen x_q7 done"
CUDA_VISIBLE_DEVICES=0 python gen_stream2.py $LM $W/x_llama 0.9 > logs/s25_x_llama.log 2>&1; log "gen x_llama done"
log ALL25B_DONE
