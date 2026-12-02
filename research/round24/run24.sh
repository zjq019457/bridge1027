#!/bin/bash
# DedupPack without document-order emission, BGE-small ranking (seed_mode=1), 1,024 tokens, four models.
# Deletes only the Qwen-14B and Qwen-32B-AWQ copies that this script downloads.
export PATH=/root/miniconda3/bin:$PATH
R=/root/autodl-tmp; cd $R/bridge1027/research; export BP_ROOT=$R
LM=$R/models/models/LLM-Research--Meta-Llama-3.1-8B-Instruct/snapshots/master; QT=$PWD/data/tok/qwen
Q7=/root/claude_chaos/models/Qwen2.5-7B-Instruct
T=qasper,multifieldqa_en,hotpotqa,2wikimqa,musique,narrativeqa
CFG="seed_mode=1 sent=1 merge=1 docorder=0 backfill=1"
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a logs/progress24.txt; }
for m in q7 llama q14 q32; do mkdir -p run24_$m/out; done
log start
(cd run24_q7 && BP_TOK=$QT python ../evalcov.py final_abl $T 100000 $CFG budget=1024) > logs/pack24q.log 2>&1 &
P1=$!
(cd run24_llama && BP_TOK=$LM python ../evalcov.py final_abl $T 100000 $CFG budget=1024) > logs/pack24l.log 2>&1 &
P2=$!
python -c "from modelscope import snapshot_download as d; print('DONE', d('Qwen/Qwen2.5-14B-Instruct', cache_dir='$R/models', ignore_file_pattern=['original/*','*.pth']))" > logs/dl24_14.log 2>&1 &
DL=$!
wait $P1 $P2
cp run24_q7/out/*.jsonl run24_q14/out/; cp run24_q7/out/*.jsonl run24_q32/out/
for m in q7 llama q14 q32; do touch run24_$m/PACK_DONE; done
log "packed: $(ls run24_q7/out | wc -l) qwen-tok, $(ls run24_llama/out | wc -l) llama-tok"
CUDA_VISIBLE_DEVICES=0 python gen_stream2.py $Q7 run24_q7 0.9 > logs/s24_q7.log 2>&1; log "7B done"
CUDA_VISIBLE_DEVICES=0 python gen_stream2.py $LM run24_llama 0.9 > logs/s24_llama.log 2>&1; log "llama done"
wait $DL
Q14=$(grep "^DONE" logs/dl24_14.log | awk '{print $2}'); log "14B at $Q14"
CUDA_VISIBLE_DEVICES=0 python gen_stream2.py $Q14 run24_q14 0.9 > logs/s24_q14.log 2>&1; log "14B done"
rm -rf $R/models/models/Qwen--Qwen2.5-14B-Instruct
python -c "from modelscope import snapshot_download as d; print('DONE', d('Qwen/Qwen2.5-32B-Instruct-AWQ', cache_dir='$R/models', ignore_file_pattern=['original/*','*.pth']))" > logs/dl24_32.log 2>&1
Q32=$(grep "^DONE" logs/dl24_32.log | awk '{print $2}'); log "32B at $Q32"
CUDA_VISIBLE_DEVICES=0 python gen_stream2.py $Q32 run24_q32 0.9 > logs/s24_q32.log 2>&1; log "32B done"
rm -rf $R/models/models/Qwen--Qwen2.5-32B-Instruct-AWQ
python score24.py | tee -a logs/progress24.txt
log ALL24_DONE
