#!/bin/bash
# Round 25 (v2, streaming): mainstream RAG pipelines as is vs + DedupPack merging, non-overlapping chunk baseline,
# a new model family.  One A100-40GB.  Packing on CPU (BGE-small rankings cached in round25/pm_cache); each model
# reads contexts packed with its own tokenizer.  Generation starts as soon as the first traces exist and picks up the
# rest as they are packed.  Order: Qwen2.5-7B -> Llama-3.1-8B -> Qwen2.5-14B -> Qwen2.5-32B-AWQ -> Phi-4.
export PATH=/root/miniconda3/bin:$PATH BP_ROOT=/root/autodl-tmp
R=/root/autodl-tmp; RES=$R/bridge1027/research; W=$RES/round25; cd $RES; mkdir -p logs
T=qasper,multifieldqa_en,hotpotqa,2wikimqa,musique,narrativeqa
TS=2wikimqa-hotpotqa-multifieldqa_en-musique-narrativeqa-qasper
QT=$RES/data/tok/qwen
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a logs/progress25.txt; }
mpath(){ until grep -q "^DONE $1 " $R/logs/dl.log 2>/dev/null; do grep -q "^FAIL $1" $R/logs/dl.log && return 1; sleep 30; done; grep "^DONE $1 " $R/logs/dl.log | awk '{print $3}'; }

pack(){  # tag tokdir
  local tag=$1 tk=$2; mkdir -p $W/$tag/out $W/$tag/pm_out
  PM_HERE=$W/$tag BP_TOK=$tk PROCS=48 python $W/pm_rows.py window3 nbr128 li256 lc1000 li1024 li512 >> logs/pack25_$tag.log 2>&1
  for B in 512 1024 2048; do [ -f $W/$tag/out/nonoverlap_budget=${B}_$TS.jsonl ] || (cd $W/$tag && BP_TOK=$tk PROCS=48 python ../nonoverlap.py $B) >> logs/pack25_$tag.log 2>&1; done
  [ -f $W/$tag/out/bge_chunk_budget=1024_$TS.jsonl ] || (cd $W/$tag && BP_TOK=$tk python ../../evalcov.py bge_chunk $T 100000 budget=1024) >> logs/pack25_$tag.log 2>&1
  [ -f $W/$tag/out/lex_rep_seed_mode=1_sent=1_budget=1024_$TS.jsonl ] || (cd $W/$tag && BP_TOK=$tk python ../../evalcov.py lex_rep $T 100000 seed_mode=1 sent=1 budget=1024) >> logs/pack25_$tag.log 2>&1
  touch $W/$tag/PACKED; log "packed $tag: $(ls $W/$tag/pm_out $W/$tag/out | grep -c jsonl) traces"
}
wanted(){  # mode(full|1024) anchors(0|1) -> file names
  for p in window3 nbr128 li256 lc1000 li1024; do for m in std dedup; do for B in 512 1024 2048; do
    [ "$1" = 1024 ] && [ $B != 1024 ] && continue
    [ $p = li1024 ] && [ $B = 512 ] && continue
    echo ms_${p}_${m}_budget=${B}_$TS.jsonl; done; done; done
  for B in 512 1024 2048; do [ "$1" = 1024 ] && [ $B != 1024 ] && [ "$3" = 1 ] && continue; echo nonoverlap_budget=${B}_$TS.jsonl; done
  [ "$2" = 1 ] && echo bge_chunk_budget=1024_$TS.jsonl && echo lex_rep_seed_mode=1_sent=1_budget=1024_$TS.jsonl
}
linkloop(){  # gendir tag mode anchors phi  -- links each wanted trace once it is complete; PACK_DONE when the tag is packed
  local g=$W/$1 tag=$2; mkdir -p $g/out
  while true; do
    local done_flag=0; [ -f $W/$tag/PACKED ] && done_flag=1
    for f in $(wanted $3 $4 $5); do
      [ -e $g/out/$f ] && continue
      for d in pm_out out; do [ -f $W/$tag/$d/$f ] && [ $(( $(date +%s) - $(stat -c %Y $W/$tag/$d/$f) )) -gt 30 ] && ln -s $W/$tag/$d/$f $g/out/$f && break; done
    done
    if [ $done_flag = 1 ]; then touch $g/PACK_DONE; break; fi
    sleep 20
  done
}
gen(){  # gendir modelpath
  log "gen $1 start"
  CUDA_VISIBLE_DEVICES=0 python gen_stream2.py $2 $W/$1 0.9 > logs/s25_$1.log 2>&1
  log "gen $1 done: $(ls $W/$1/preds | grep -c 'preds.jsonl$') preds"
}

log "run25 v2 (streaming) start"
pack q $QT &
linkloop g_q7 q full 1 0 &
Q7=$(mpath Qwen/Qwen2.5-7B-Instruct) || { log "7B download failed"; exit 1; }
( LM=$(mpath LLM-Research/Meta-Llama-3.1-8B-Instruct) && { linkloop g_llama l full 0 0 & pack l $LM; wait; } ) &
gen g_q7 $Q7
LM=$(mpath LLM-Research/Meta-Llama-3.1-8B-Instruct) && gen g_llama $LM
linkloop g_q14 q 1024 0 0 &
linkloop g_q32 q 1024 0 0 &
Q14=$(mpath Qwen/Qwen2.5-14B-Instruct) && gen g_q14 $Q14
( PHI=$(mpath LLM-Research/phi-4) && { linkloop g_phi p 1024 1 1 & pack p $PHI; wait; } ) &
Q32=$(mpath Qwen/Qwen2.5-32B-Instruct-AWQ) && gen g_q32 $Q32
PHI=$(mpath LLM-Research/phi-4) && gen g_phi $PHI
log ALL25_DONE
