#!/bin/bash
# Power the instance off after 15 consecutive idle minutes.  Idle = GPU at 0 %, < 15 s of CPU and < 10 MB of network in that minute.
# Data under /root/autodl-tmp survives a shutdown.   Cancel: touch /root/autodl-tmp/NO_SHUTDOWN
L=/root/autodl-tmp/idle_shutdown.log; idle=0
cpu(){ awk '/usage_usec/{print int($2/1000000)}' /sys/fs/cgroup/cpu.stat; }
net(){ awk -F'[: ]+' '/eth|ens/{s+=$2} END{print int(s/1048576)}' <(sed 's/^ *//' /proc/net/dev); }
c0=$(cpu); n0=$(net); echo "$(date) watchdog start" >> $L
while true; do
  g=0; for i in $(seq 12); do sleep 5; u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | sort -n | tail -1); [ "${u:-0}" -gt "$g" ] && g=$u; done
  c1=$(cpu); n1=$(net); dc=$((c1-c0)); dn=$((n1-n0)); c0=$c1; n0=$n1
  if [ "$g" -gt 0 ] || [ $dc -ge 15 ] || [ $dn -ge 10 ] || [ -e /root/autodl-tmp/NO_SHUTDOWN ]; then idle=0; else idle=$((idle+1)); fi
  echo "$(date +%H:%M:%S) gpu=$g cpu=${dc}s net=${dn}MB idle=$idle" >> $L
  if [ $idle -ge 15 ]; then echo "$(date) idle 15 min: shutdown" >> $L; sync; /usr/bin/shutdown; sleep 600; fi
done
