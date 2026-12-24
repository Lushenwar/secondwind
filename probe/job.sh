#!/bin/bash
# Second round: which operation flips the token. Every failure is counted and none is retried.
export PYTHONPATH=$PWD:$PWD/tests:$PWD/probe PYTHONDONTWRITEBYTECODE=1
lscpu | grep -E "Model name|^CPU\(s\)|Flags|Model:|Family"
python -c 'import torch; print("CAPABILITY", torch.backends.cpu.get_cpu_capability(), "threads", torch.get_num_threads())'
MKL_VERBOSE=1 python -c 'import torch; torch.backends.mkldnn.set_flags(False); a = torch.randn(4, 64); a @ torch.randn(64, 64)' | grep oneMKL
for setting in A=1 ATEN_CPU_CAPABILITY=default ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=COMPATIBLE; do
  echo "SETTING $setting"
  env $setting python probe/operations.py
done
for n in 1 2 3; do
  export PROBE_DIR=$(mktemp -d) PROBE_TITLE="all-$n"
  timeout 300 python -m pytest -q -p logged --tb=line -k test_random_events_in_any_order tests/test_router.py > $PROBE_DIR/out 2>&1
  code=$?
  grep -E "^\[router|^FAILED|^ERROR|passed|failed" $PROBE_DIR/out | cut -c1-900
  echo "SUITE 'all-$n' A=1 exit=$code"
done
exit 0
