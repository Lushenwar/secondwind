# secondwind

A language model server that survives `kill -9`. One worker process writes up to 16 replies at once. If it is killed halfway through, another one takes over and finishes all of them. No token is lost and none is sent twice.

![Two runs side by side, each with eight chats on one worker that is killed mid-sentence. Without a backup all eight replies stop for 10.99 seconds, with the KV backup for 0.33 seconds.](demo.gif)

*Two real runs of the server on a laptop CPU with eight chats of about 300 tokens each, drawn from their token logs at real speed and lined up at the kill. Rereading is much slower on a CPU than on a GPU, so the GPU numbers below are different.*

<!-- headline: written by bench/report.py -->
**With 16 chats of 4,000 tokens in bf16 on an NVIDIA L4, a crash pauses the worst chat for 375 ms instead of 2289 ms.** All 16 go on with the other worker.

**With one 16,000-token chat, it is 93 ms instead of 661 ms.** Without a backup, the next worker has to reread the whole chat. With one, it loads the model's KV cache, its memory of the chat, and goes on.

**The backup also keeps the reply the same.** After random kills of one chat in bf16, rereading changed 9 of 100 replies. The backup changed 0 of 100. bf16 numbers are coarse, and rereading does the same sums in one big batch instead of token by token, so the last digits round differently. When two next tokens are almost tied, that can pick the other one, and the rest of the reply follows it. The backup puts back the exact bytes, so nothing is rounded again. With many chats, being written together changes the rounding too, crash or no crash.

**What it does not do:**

- It does not clearly help one short chat, up to 2,000 tokens in bf16.
- It is not a fast server. One chat gets only about 34 tokens per second on the L4.
<!-- end of headline -->

It runs Qwen2.5 with a model and KV cache written from scratch in PyTorch. The tests kill real processes with SIGKILL and compare every reply, token by token, with one that was never interrupted. In fp32 they must be identical, with one exception: rounding may decide between two tokens that are tied. The tests then check that it really was a tie (less than 0.001 between the two best logits, where a gap of 2 is typical) and that the rest is exactly what the model writes after that token. A random crash test in fp64, where such ties do not occur, allows no exception. In bf16, writing chats together already changes some replies, and the results below count that separately.

## How it works

```
                      tokens, one by one
  you  <----------  router  <-----------------  worker A (writes all chats)
                      |  keeps the log of           |
                      |  every token sent           |  saves each token's
                      |                             v  KV entries first
                      |                      one KV backup per chat, in shared
                      |                      memory owned by its own process
                      |                             |
                      +----------------------->  worker B (standby)
                        "A died, go on from         loads the backups,
                         token 41"                  writes token 41
```

1. The **router** logs each token before you see it. That log decides what has been sent. New chats wait in a queue in which users take turns.
2. The active **worker** writes all its chats together: each round reads new prompts, then gives every chat one token in a single pass. A chat can join or leave after any round.
3. Before it sends a token, the worker copies that token's KV cache entries to shared memory. A length written last marks how much of the copy is complete, so half a copy is never used.
4. Each worker holds a lock that the kernel marks when it dies, so the router notices within a few milliseconds. A closed pipe is the second sign. When a worker is alive but stuck, its heartbeat stops and the router kills it.
5. The **standby worker** gets all the chats at once, shortest first. It checks each backup (model, dtype, shape, tokens and a checksum per token), loads it, and runs only the last token through the model.
6. If a backup is missing, damaged or belongs to something else, the worker rereads that chat instead. That is slower for long chats, and in bf16 it can change the wording of the rest, but still no token is lost or repeated.
7. A chat whose worker has died twice without a new token is sent on alone. If it keeps killing workers, only that chat is given up.

## Quick start

You need Linux (WSL2 works), [uv](https://docs.astral.sh/uv/), about 4 GB of free memory and 5 GB of disk. No GPU is needed.

```bash
git clone https://github.com/Lushenwar/secondwind
cd secondwind
uv venv --python 3.14 .venv
uv pip install -r requirements.txt --index-strategy unsafe-best-match
.venv/bin/python -m secondwind.download_model
.venv/bin/python demo.py --kill-after 40
.venv/bin/python demo.py --chats 8 --kill-after 40
```

The demo kills the active worker after 40 tokens per chat. The text changes color where the other worker takes over. To pull the trigger yourself, leave out `--kill-after` and run the `kill -9` command it prints in another terminal. `--no-backup` shows recovery by rereading, and `--check` compares the reply with an uninterrupted one.

Run the tests:

```bash
.venv/bin/python -m pytest -m "not real_weights"   # tiny random model, no download needed
.venv/bin/python -m pytest                         # everything, with the real model
```

## HTTP API

A server with the chat completions API of OpenAI, streaming or not:

```bash
.venv/bin/python -m secondwind.server --port 8000
```

Ask for a story in one terminal:

```bash
curl -N localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen2.5-0.5B", "stream": true, "max_tokens": 120,
  "messages": [{"role": "user", "content": "Tell me a story about a lighthouse."}]}'
```

and kill the worker that writes it in another:

```bash
kill -9 $(curl -s localhost:8000/health | grep -oP '"active_pid": \K[0-9]+')
```

The text pauses and goes on over the same connection. It ends like an uninterrupted one. The official Python client works too:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
for chunk in client.chat.completions.create(model="Qwen2.5-0.5B", stream=True, messages=[{"role": "user", "content": "Hello"}]):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

- It listens on 127.0.0.1 only and has no login.
- Replies are always the most likely one. `temperature` may be left out or 0. Options that would change the reply, such as `stop`, `seed` or `tools`, are refused with an error instead of being ignored.
- With `"ignore_eos": true`, a reply goes on past the end token until `max_tokens`, also after a crash. The default is `false`. End tokens are counted in the usage but not shown. In the Python client, pass it as `extra_body={"ignore_eos": True}`.
- Up to 16 chats are written together and more wait, up to 64 in all. A chat ends when its client disconnects.
- Qwen2.5-0.5B is a small base model, not tuned for chat. Expect simple answers that often run on to the token limit.

### Benchmark with inference-perf

[inference-perf](https://github.com/kubernetes-sigs/inference-perf) works with the server as it is. Start the server in one terminal:

```bash
.venv/bin/python -m secondwind.server --port 8000
```

and the benchmark in another, also from this folder:

```bash
inference-perf --config_file bench/inference_perf.yml
```

It sends 8 requests, 4 at a time, with 50 random prompt tokens and exactly 100 reply tokens each. The report is written to `results/inference-perf`. To kill the worker while it writes the first 4 replies, start this in a third terminal just before the benchmark:

```bash
until curl -s localhost:8000/health | grep -q '"chats": 4'; do sleep 0.1; done
sleep 10
kill -9 $(curl -s localhost:8000/health | grep -oP '"active_pid": \K[0-9]+')
```

**These numbers are from a laptop CPU** (Snapdragon, 10 cores, WSL2) with Qwen2.5-0.5B in fp32, and say nothing about a GPU. Each is the median of 3 runs, with the lowest and highest in brackets:

| | no kill | worker killed mid-stream |
|---|---:|---:|
| finished / failed requests | 8 / 0 | 8 / 0 |
| reply tokens, of 800 asked for | 800 | 800 |
| output tokens per second | 12.8 (11.7-13.5) | 11.7 (10.3-13.6) |
| mean time to first token | 3.3 s (2.7-4.0) | 2.1 s (1.9-2.6) |
| median time between tokens | 228 ms (199-235) | 235 ms (202-247) |
| pause of the 4 replies at the kill | - | 1.2 s (0.8-1.6) |

- Every kill hit 4 replies after 25 to 40 of their 100 tokens. All 48 replies of the 6 runs have the full length, and the text after a kill is the same as without one.
- The runs differ too much to compare the speed of the two columns. The first token comes before the kill or long after it, so that difference is noise.
- The pause is measured from the token times in `per_request_lifecycle_metrics.json`. The longest gap in the summary is no use for it: even without a kill it is about 2 seconds, because all replies wait while a new prompt is read.
- `token_count_mismatches` is 2 in every run, with or without a kill. inference-perf counts the tokens of the text again, and random text does not always split into the same tokens. `ignore_eos_shortfalls`, the replies that ended too early, is 0.

Measured with inference-perf 0.7.1 plus later changes from its main branch (867ee5d).

## Results

Two ways to recover are compared: **rereading** each chat in a fast forward pass, and **restoring** its KV backup. Chats of similar length are reread together. All numbers are from GPUs on Modal and are generated from the raw files in [`results/gpu`](results/gpu). [`results/summary.md`](results/summary.md) has every stage, minimum and maximum.

On the GPU, replies of the 0.5B, 1.5B and 3B models also match Hugging Face token by token in fp32.

### Many chats at once

<!-- many chats: written by bench/report.py -->
![Longest silence after a crash against the number of chats](results/many.svg)

All chats are being written when their worker is killed. The pause here is the longest time a chat gets no token from then on. The table shows the worst chat of a crash in milliseconds: the median over the crashes, and the highest in brackets.

| tokens in each chat | chats | bf16, reread | bf16, backup | fp32, reread | fp32, backup |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 1 | 49 (54) | 60 (69) | 101 (109) | 63 (72) |
| 1,000 | 4 | 111 (133) | 63 (132) | 459 (503) | 65 (82) |
| 1,000 | 8 | 232 (246) | 79 (95) | 965 (1018) | 89 (221) |
| 1,000 | 16 | 511 (556) | 117 (144) | 1903 (1987) | 207 (264) |
| 4,000 | 1 | 113 (122) | 63 (77) | 488 (551) | 77 (82) |
| 4,000 | 4 | 536 (614) | 85 (140) | 2057 (2150) | 114 (140) |
| 4,000 | 8 | 1104 (1129) | 131 (271) | 4124 (4218) | 282 (408) |
| 4,000 | 16 | 2289 (2331) | 375 (417) | 8263 (8469) | 540 (680) |

- **0.5B, fp32, one L4, 250, 1,000 and 4,000 tokens mixed** (20 crashes per number): with 15 chats, the median chat paused for 313 ms with the backup and 2529 ms with rereading. While writing, 15 chats together get 452 tokens per second with the backup. That is 4.9% less than without the backup. The backups take 666 MB.
- **0.5B, fp32, one L4, 1,000 tokens each** (20 crashes per number): with 16 chats, the median chat paused for 206 ms with the backup and 1903 ms with rereading. While writing, 16 chats together get 489 tokens per second with the backup, against 35 for one chat. That is 8.7% less than without the backup. The backups take 415 MB.
- **0.5B, fp32, one L4, 4,000 tokens each** (20 crashes per number): with 16 chats, the median chat paused for 449 ms with the backup and 6186 ms with rereading. While writing, 16 chats together get 478 tokens per second with the backup, against 34 for one chat. That is 5.7% less than without the backup. The backups take 1596 MB.
- **0.5B, bf16, one L4, 250, 1,000 and 4,000 tokens mixed** (20 crashes per number): with 15 chats, the median chat paused for 228 ms with the backup and 689 ms with rereading. While writing, 15 chats together get 432 tokens per second with the backup. That is 4.8% less than without the backup. The backups take 333 MB.
- **0.5B, bf16, one L4, 1,000 tokens each** (20 crashes per number): with 16 chats, the median chat paused for 117 ms with the backup and 511 ms with rereading. While writing, 16 chats together get 482 tokens per second with the backup, against 34 for one chat. That is 7.0% less than without the backup. The backups take 208 MB.
- **0.5B, bf16, one L4, 4,000 tokens each** (20 crashes per number): with 16 chats, the median chat paused for 308 ms with the backup and 1669 ms with rereading. While writing, 16 chats together get 479 tokens per second with the backup, against 35 for one chat. That is 3.9% less than without the backup. The backups take 798 MB.

**By chat length**, 0.5B, fp32, one L4, 250, 1,000 and 4,000 tokens mixed. Short chats go first, but with rereading they are stopped again while the long ones are read:

| chats | mode | prompt tokens | first new token after ms, median (min-max) | detect | ready to read or write | first new token | longest silence, median (max) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 15 | reread | 250 | 295 (213-412) | 2 | 117 | 137 | 2517 (2540) |
| 15 | reread | 1,000 | 829 (767-968) | 2 | 118 | 692 | 2517 (2540) |
| 15 | reread | 4,000 | 3339 (3207-3501) | 2 | 118 | 3200 | 3339 (3501) |
| 15 | backup | 250 | 234 (140-318) | 1 | 182 | 45 | 234 (318) |
| 15 | backup | 1,000 | 307 (247-379) | 1 | 256 | 48 | 307 (379) |
| 15 | backup | 4,000 | 417 (365-487) | 1 | 346 | 65 | 417 (487) |

**By chat length**, 0.5B, bf16, one L4, 250, 1,000 and 4,000 tokens mixed. Short chats go first, but with rereading they are stopped again while the long ones are read:

| chats | mode | prompt tokens | first new token after ms, median (min-max) | detect | ready to read or write | first new token | longest silence, median (max) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 15 | reread | 250 | 99 (82-334) | 2 | 61 | 36 | 685 (706) |
| 15 | reread | 1,000 | 311 (257-497) | 1 | 62 | 248 | 685 (706) |
| 15 | reread | 4,000 | 995 (942-1180) | 1 | 62 | 927 | 995 (1180) |
| 15 | backup | 250 | 112 (100-149) | 1 | 70 | 42 | 124 (149) |
| 15 | backup | 1,000 | 228 (159-268) | 1 | 136 | 52 | 228 (268) |
| 15 | backup | 4,000 | 310 (283-354) | 1 | 256 | 53 | 310 (354) |

**What changed a reply**, in its first 40 tokens. No reply lost or repeated a token. In bf16, the result depends on which prompts are read in one pass, so even without a crash two runs can differ:

| replies that changed | bf16, reread | bf16, backup | fp32, reread | fp32, backup |
|---|---:|---:|---:|---:|
| written with other chats, against alone | 47 of 146 | 49 of 146 | 0 of 146 | 0 of 146 |
| written with the same chats again, no crash | 109 of 730 | 0 of 730 | 0 of 730 | 0 of 730 |
| after a crash, against no crash | 437 of 1460 | 0 of 1460 | 0 of 1460 | 0 of 1460 |

**Random kills** with up to 16 chats at once, against each chat alone. Writing chats together changes bf16 replies too, so not every change here comes from the kill:

| dtype | recovery | SIGKILLs | replies | replies changed | gap between the two best logits there |
|---|---|---:|---:|---:|---:|
| fp32 | reread | 100 | 931 | 0 | - |
| fp32 | backup | 100 | 858 | 0 | - |
| bf16 | reread | 100 | 931 | 204 | 0 to 0.125 |
| bf16 | backup | 100 | 858 | 203 | 0 to 0.125 |
<!-- end of many chats -->

### One chat

The pauses of the 0.5B model on one L4 were measured with many-chat support in place. The other models and GPUs, and the random kills in this part, were measured with an earlier version that noticed a crash more slowly.

<!-- results: written by bench/report.py -->
![Pause after a crash against chat length](results/main.svg)

Median pause in milliseconds with one chat, Qwen2.5-0.5B on one NVIDIA L4, 20 crashes per number. bf16 is how the model is stored and normally run. fp32 is slower and more exact:

| tokens in the chat | bf16, reread | bf16, backup | fp32, reread | fp32, backup |
|---:|---:|---:|---:|---:|
| 60 | 46 | 52 | 38 | 60 |
| 250 | 48 | 53 | 44 | 61 |
| 500 | 51 | 58 | 53 | 65 |
| 1,000 | 49 | 60 | 105 | 74 |
| 2,000 | 54 | 64 | 227 | 72 |
| 4,000 | 113 | 64 | 495 | 77 |
| 8,000 | 267 | 72 | 1268 | 93 |
| 16,000 | 661 | 93 | 3329 | 148 |

- **Finding the dead worker** takes about 1 ms of every pause, with or without a backup.
- **Speed:** with the backup on, the median tokens per second were 2.2% lower in the middle case (-0.2% to 4.2% across lengths).
- **First token:** at 16,000 tokens it comes 114 ms later in fp32 and 59 ms later in bf16, because the prompt is saved first.
- **Memory:** a 16,000-token backup takes 393 MB in fp32 and 197 MB in bf16.
- **Same reply:** after these crashes, 0 of 800 replies changed with the backup and 10 of 800 with rereading. There the two best tokens were at most 0.125 logits apart.

### Random kills

Workers with one chat were killed with SIGKILL at random moments, half-sent messages and half-made copies included. A reply counts as changed if any token differs from the uninterrupted one. No reply lost or repeated a token.

| dtype | recovery | SIGKILLs | replies | replies changed | gap between the two best logits there |
|---|---|---:|---:|---:|---:|
| fp32 | reread | 200 | 200 | 0 | - |
| fp32 | backup | 200 | 200 | 0 | - |
| bf16 | reread | 100 | 100 | 9 | 0 to 0.125 |
| bf16 | backup | 100 | 100 | 0 | - |

### Where the backup wins

"Clearly wins" means that at this length and every longer one, the slowest backup pause beat the fastest reread. Rows where noticing the crash took over 100 ms were measured before the workers held a lock that tells the router at once:

| model and GPU | backup clearly wins from | pause at 16,000 tokens: reread | backup | noticing the crash, in each pause |
|---|---:|---:|---:|---:|
| 0.5B, fp32, one L4 | 1,000 tokens | 3329 ms | 148 ms | 1 ms |
| 0.5B, bf16, one L4 | 4,000 tokens | 661 ms | 93 ms | 1 ms |
| 1.5B, fp32, one L4 | 250 tokens | 7720 ms | 507 ms | 158 ms |
| 1.5B, bf16, one L4 | 2,000 tokens | 1864 ms | 346 ms | 172 ms |
| 3B, bf16, one L4 | 1,000 tokens | 3204 ms | 400 ms | 165 ms |
| 0.5B, fp32, two L4s | 2,000 tokens | 3370 ms | 300 ms | 162 ms |
| 0.5B, bf16, two L4s | 8,000 tokens | 780 ms | 223 ms | 148 ms |
| 0.5B, bf16, one A100 | 16,000 tokens | 334 ms | 228 ms | 160 ms |
| 3B, bf16, one A100 | 4,000 tokens | 934 ms | 328 ms | 176 ms |

![Larger models](results/sizes.svg)

![Other GPU setups](results/gpus.svg)
<!-- end of results -->

## The tradeoff

The backup matters most with many chats, long chats, slow number formats and big models. Rereading has to process every token of every chat again, so its pause grows with all of them. Restoring grows far more slowly. For one short chat on a fast GPU, rereading is as quick or quicker.

The price is CPU memory for as long as a chat lasts, a slightly later first token, and some speed while writing. The tables above show both speeds.

## Known limits

- **The router is a single point of failure.** If it dies, the log and the reply are gone.
- **At most 16 chats at a time**, on one active worker and one machine. More chats wait in a queue. The backup does not survive a reboot.
- **A crash stops every chat of the worker**, not just one, until the other worker has taken them over.
- **A standby worker costs a full copy of the model** in GPU memory, or a second GPU.
- **A frozen worker takes longer to notice than a dead one**: 3 seconds without a heartbeat, or 60 seconds if only its main thread hangs.
- **Rereading can change a reply.** This happens in bf16 when two tokens are almost tied (see Random kills), and also applies whenever a damaged or missing backup forces a reread. With many chats in bf16, a restored chat can change as well, because the chats it is computed with may differ after the crash.
- **fp32 makes such changes rare, not impossible.** None of the fp32 replies measured on the L4 changed, but that is a measurement, not a guarantee. On some x86 CPUs, one reply of the tiny test model gets another token when the server writes it than when it is generated alone, with or without a crash: the two best logits, about 21.8, are less than 0.00001 apart there.
- **A worker stopped with SIGSTOP stays behind if the router is killed too.** Any other worker ends itself.
- **A frozen backup process** can hold up all chats for up to 5 seconds when a new chat starts. Then it is replaced.
- **A worker that even SIGKILL cannot end**, because it hangs in a driver before its lock is released, would keep its chats waiting.
- **The checksums find accidents, not attacks.**
- Speeds were measured in Modal's sandbox with an unoptimized Python model. Generation is slower than in a production server, so the cost of the backup per token would weigh more there.

## Repeat the GPU runs

`bench/modal_app.py` runs one command on a Modal GPU. Every run costs money.

```bash
uv pip install -r requirements-modal.txt --index-strategy unsafe-best-match
.venv/bin/modal setup
.venv/bin/modal run bench/modal_app.py --step prepare --size 0.5B
.venv/bin/modal run bench/modal_app.py --step check_shared
.venv/bin/modal run bench/modal_app.py --step benchmark --name my-run --args "--dtype bfloat16 --lengths 1000 16000 --repeats 5"
.venv/bin/modal run bench/modal_app.py --step many_chats --name my-many --args "--dtype bfloat16 --lengths 1000 --repeats 10 --seed 3"
.venv/bin/python bench/report.py
```

The last command rebuilds the tables and charts from everything in `results/gpu`.
