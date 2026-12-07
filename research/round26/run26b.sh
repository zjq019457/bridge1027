#!/bin/bash
# Resume of run26 after the numpy repair: generation only (traces are packed); the 32B download from run26 keeps running.
export PATH=/root/miniconda3/bin:$PATH
R=/root/autodl-tmp; cd $R/bridge1027/research; export BP_ROOT=$R
LM=$R/models/models/LLM-Research--Meta-Llama-3.1-8B-Instruct/snapshots/master
Q7=/root/claude_chaos/models/Qwen2.5-7B-Instruct
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a logs/progress26.txt; }
ms(){ python -c "from modelscope import snapshot_download as d; print('DONE', d('$1', cache_dir='$R/models', ignore_file_pattern=['original/*','*.pth']))"; }
free(){ df -h $R | tail -1 | awk '{print $4}'; }
n(){ ls $1/preds | grep -c 'preds.jsonl$'; }
rm -f p26*/preds/*.lock
log "run26b: resume"
CUDA_VISIBLE_DEVICES=0 python gen_stream2.py $Q7 p26q7 0.9 > logs/s26_q7.log 2>&1; log "7B done: $(n p26q7)/7"
CUDA_VISIBLE_DEVICES=0 python gen_stream2.py $LM p26ll 0.9 > logs/s26_llama.log 2>&1; log "Llama done: $(n p26ll)/4"
until grep -q "^DONE" logs/dl26_32.log; do pgrep -f "Qwen2.5-32B-Instruct-AWQ" > /dev/null || { log "32B download died"; exit 1; }; sleep 30; done
Q32=$(grep "^DONE" logs/dl26_32.log | awk '{print $2}'); log "32B at $Q32"
CUDA_VISIBLE_DEVICES=0 python gen_stream2.py $Q32 p26q32 0.9 > logs/s26_q32.log 2>&1; log "32B done: $(n p26q32)/11"
[ $(n p26ll) -eq 4 ] && rm -rf $R/models/models/LLM-Research--Meta-Llama-3.1-8B-Instruct
rm -rf $R/models/models/Qwen--Qwen2.5-32B-Instruct-AWQ
log "removed 32B and Llama; $(free) free"
ms Qwen/Qwen2.5-14B-Instruct > logs/dl26_14.log 2>&1
Q14=$(grep "^DONE" logs/dl26_14.log | awk '{print $2}'); [ -z "$Q14" ] && { log "14B download failed"; exit 1; }
log "14B at $Q14"
CUDA_VISIBLE_DEVICES=0 python gen_stream2.py $Q14 p26q14 0.9 > logs/s26_q14.log 2>&1; log "14B done: $(n p26q14)/7"
rm -rf $R/models/models/Qwen--Qwen2.5-14B-Instruct
log ALL26_DONE
