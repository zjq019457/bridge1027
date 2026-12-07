#!/bin/bash
# EXIT and CPC at 512 and 2,048 tokens (7B, Llama-8B, 14B) and at all budgets on 32B;
# Provence + DedupPack on the Qwen models (Llama already done). Scores are cached; this only packs and generates.
# Disk: Llama (on disk) + 32B-AWQ fit together; 14B is downloaded after both are removed.
export PATH=/root/miniconda3/bin:$PATH
R=/root/autodl-tmp; cd $R/bridge1027/research; export BP_ROOT=$R
LM=$R/models/models/LLM-Research--Meta-Llama-3.1-8B-Instruct/snapshots/master; QT=$PWD/data/tok/qwen
Q7=/root/claude_chaos/models/Qwen2.5-7B-Instruct
T=qasper,multifieldqa_en,hotpotqa,2wikimqa,musique,narrativeqa
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a logs/progress26.txt; }
ms(){ python -c "from modelscope import snapshot_download as d; print('DONE', d('$1', cache_dir='$R/models', ignore_file_pattern=['original/*','*.pth']))"; }
free(){ df -h $R | tail -1 | awk '{print $4}'; }
pk(){ D=$1; TK=$2; shift 2; (cd $D && CUDA_VISIBLE_DEVICES="" BP_TOK=$TK RC_THREADS=1 python ../evalcov.py "$@" >> ../logs/pack26.log 2>&1); }
log "start; $(free) free"
rm -rf $R/models/models/LLM-Research--Mistral-7B-Instruct-v0.2
ms Qwen/Qwen2.5-32B-Instruct-AWQ > logs/dl26_32.log 2>&1 &
DL32=$!
mkdir -p p26q/out p26l/out p26q7/preds p26q14/preds p26q32/out p26ll/preds
for b in 512 2048; do for m in exit_ext cpc_ext; do
  pk p26q $QT $m $T 100000 budget=$b &
  pk p26l $LM $m $T 100000 budget=$b &
done; done; wait $(jobs -p | grep -v "^$DL32$")
cp $R/pd_tmp_q/out/provence_dedup_budget=*.jsonl p26q/out/
ln -sfn ../p26q/out p26q7/out; ln -sfn ../p26q/out p26q14/out; ln -sfn ../p26l/out p26ll/out
cp p26q/out/*.jsonl p26q32/out/; cp p23q/out/exit_ext_*.jsonl p23q/out/cpc_ext_*.jsonl p26q32/out/
for d in p26q7 p26q14 p26q32 p26ll; do touch $d/PACK_DONE; done
log "packed: $(ls p26q/out | wc -l) qwen traces, $(ls p26l/out | wc -l) llama traces, $(ls p26q32/out | wc -l) for 32B"
CUDA_VISIBLE_DEVICES=0 python gen_stream2.py $Q7 p26q7 0.9 > logs/s26_q7.log 2>&1; log "7B done: $(ls p26q7/preds | grep -c 'preds.jsonl$')"
CUDA_VISIBLE_DEVICES=0 python gen_stream2.py $LM p26ll 0.9 > logs/s26_llama.log 2>&1; log "Llama done: $(ls p26ll/preds | grep -c 'preds.jsonl$')"
wait $DL32; Q32=$(grep "^DONE" logs/dl26_32.log | awk '{print $2}'); [ -z "$Q32" ] && { log "32B download failed"; exit 1; }
log "32B at $Q32"
CUDA_VISIBLE_DEVICES=0 python gen_stream2.py $Q32 p26q32 0.9 > logs/s26_q32.log 2>&1; log "32B done: $(ls p26q32/preds | grep -c 'preds.jsonl$')"
rm -rf $R/models/models/Qwen--Qwen2.5-32B-Instruct-AWQ $R/models/models/LLM-Research--Meta-Llama-3.1-8B-Instruct
log "removed 32B and Llama; $(free) free"
ms Qwen/Qwen2.5-14B-Instruct > logs/dl26_14.log 2>&1
Q14=$(grep "^DONE" logs/dl26_14.log | awk '{print $2}'); [ -z "$Q14" ] && { log "14B download failed"; exit 1; }
log "14B at $Q14"
CUDA_VISIBLE_DEVICES=0 python gen_stream2.py $Q14 p26q14 0.9 > logs/s26_q14.log 2>&1; log "14B done: $(ls p26q14/preds | grep -c 'preds.jsonl$')"
rm -rf $R/models/models/Qwen--Qwen2.5-14B-Instruct
log ALL26_DONE
