#!/bin/bash
# One job: name the CPU, then measure. Every failure is counted and none is retried.
export PYTHONPATH=$PWD:$PWD/tests:$PWD/probe PYTHONDONTWRITEBYTECODE=1
extra=$1
lscpu | grep -E "Model name|^CPU\(s\)|Thread|Core|Flags|Vendor|Model:|Family|Stepping"
free -m | head -2
python -c 'import torch; print("CAPABILITY", torch.backends.cpu.get_cpu_capability(), "threads", torch.get_num_threads()); print(torch.__config__.show())'
MKL_VERBOSE=1 python -c 'import torch; torch.backends.mkldnn.set_flags(False); a = torch.randn(4, 64); a @ torch.randn(64, 64)' | head -4
probe() { env $1 timeout 200 python probe/engine_probe.py $2 $3; echo "PROBE '$1' threads=$2 exit=$?"; }
probe A=1
for setting in ATEN_CPU_CAPABILITY=default ATEN_CPU_CAPABILITY=avx2 ATEN_CPU_CAPABILITY=avx512 \
    MKL_ENABLE_INSTRUCTIONS=AVX2 MKL_ENABLE_INSTRUCTIONS=AVX512 MKL_ENABLE_INSTRUCTIONS=SSE4_2 \
    MKL_CBWR=COMPATIBLE MKL_CBWR=AVX2 MKL_CBWR=AVX2,STRICT MKL_CBWR=AVX512; do
  probe $setting quick
done
probe A=1 1 quick
probe A=1 2 quick
suite() {  # <title> <setting> <pytest arguments>
  title=$1 setting=$2; shift 2
  export PROBE_DIR=$(mktemp -d) PROBE_TITLE="$title"
  env $setting timeout 300 python -m pytest -q -p logged --tb=line -rA "$@" > $PROBE_DIR/out 2>&1
  code=$?
  grep -E "^\[router|^FAILED|^ERROR|passed|failed|At index, no kills" $PROBE_DIR/out | cut -c1-900
  echo "SUITE '$title' $setting exit=$code"
  [ $code -le 1 ] || tail -30 $PROBE_DIR/out
  rm -r $PROBE_DIR
}
suite no-kills A=1 probe/test_no_kills.py
suite all-1 A=1 -k test_random_events_in_any_order tests/test_router.py
suite all-2 A=1 -k test_random_events_in_any_order tests/test_router.py
seed0='test_random_events_in_any_order and 0'
for n in 1 2 3; do suite seed0-$n A=1 -k "$seed0" tests/test_router.py; done
suite forced $extra -k "$seed0" tests/test_router.py
exit 0
