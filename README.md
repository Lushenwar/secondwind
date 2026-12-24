# secondwind

A language model server that survives `kill -9`. If the process that is writing your reply is killed halfway through, another one takes over and finishes the same reply. No token is lost and none is sent twice.

![Two chats side by side. Each worker is killed mid-sentence. Without a backup the reply stops for 3.34 seconds, with the KV backup for 0.13 seconds.](demo.gif)

*Two real runs of `demo.py` on a laptop CPU, drawn from their token logs at real speed and lined up at the kill. The chat is 634 tokens long at that point. Rereading is much slower on a CPU than on a GPU, so the GPU numbers below are different.*

<!-- headline: written by bench/report.py -->
**With a 16,000-token chat in bf16 on an NVIDIA L4, a crash pauses the reply for 245 ms instead of 812 ms.** Without a backup, the next worker has to reread the whole chat. With one, it loads the model's KV cache, its memory of the chat, and goes on. This is one chat alone on the worker.

**The backup also keeps the reply the same.** After random kills of one chat in bf16, rereading changed 9 of 100 replies. The backup changed 0 of 100. bf16 numbers are coarse, and rereading does the same sums in one big batch instead of token by token, so the last digits round differently. When two next tokens are almost tied, that can pick the other one, and the rest of the reply follows it. The backup puts back the exact bytes, so nothing is rounded again. With many chats, being written together changes the rounding too, crash or no crash.

**What it does not do:**

- It does not clearly help one short chat, up to 2,000 tokens in bf16.
- It is not a fast server. One chat gets only about 35 tokens per second on the L4.
<!-- end of headline -->

It runs Qwen2.5 with a model and KV cache written from scratch in PyTorch. The tests kill real processes with SIGKILL and compare every reply, token by token, with one that was never interrupted.

## How it works

```
                      tokens, one by one
  you  <----------  router  <-----------------  worker A (writing)
                      |  keeps the log of           |
                      |  every token sent           |  saves each token's
                      |                             v  KV entries first
                      |                      KV backup in shared memory,
                      |                      owned by its own process
                      |                             |
                      +----------------------->  worker B (standby)
                        "A died, go on from         loads the backup,
                         token 41"                  writes token 41
```

1. The **router** logs each token before you see it. That log decides what has been sent.
2. The active **worker** copies the KV cache entries of each token to shared memory, and only then sends the token. A length written last marks how much of the copy is complete, so half a copy is never used.
3. When a worker dies, its pipe closes and the router notices. When it is alive but stuck, its heartbeat stops and the router kills it.
4. The **standby worker** checks the backup (model, dtype, shape, tokens and a checksum per token), loads it, and runs only the last token through the model.
5. If the backup is missing, damaged or belongs to something else, the worker rereads the whole chat instead. That is slower for long chats, and in bf16 it can change the wording of the rest, but still no token is lost or repeated.

## Quick start

You need Linux (WSL2 works), [uv](https://docs.astral.sh/uv/), about 4 GB of free memory and 5 GB of disk. No GPU is needed.

```bash
git clone https://github.com/Lushenwar/secondwind
cd secondwind
uv venv --python 3.14 .venv
uv pip install -r requirements.txt --index-strategy unsafe-best-match
.venv/bin/python -m secondwind.download_model
.venv/bin/python demo.py --kill-after 40
```

The demo kills the active worker after 40 tokens. The text changes color where the other worker takes over. To pull the trigger yourself, leave out `--kill-after` and run the `kill -9` command it prints in another terminal. `--no-backup` shows recovery by rereading, and `--check` compares the reply with an uninterrupted one.

Run the tests:

```bash
.venv/bin/python -m pytest -m "not real_weights"   # tiny random model, no download needed
.venv/bin/python -m pytest                         # everything, with the real model
```

## Results

Two ways to recover are compared: **rereading** the chat in one fast forward pass, and **restoring** the KV backup. All numbers are from GPUs on Modal and are generated from the raw files in [`results/gpu`](results/gpu). [`results/summary.md`](results/summary.md) has every stage, minimum and maximum.

The benchmark ran before the heartbeats were added. A shorter run with them (`smoke-final-bf16.json`) gave medians inside the ranges measured earlier. On the GPU, replies of the 0.5B, 1.5B and 3B models also match Hugging Face token by token in fp32.

<!-- results: written by bench/report.py -->
![Pause after a crash against chat length](results/main.svg)

Median pause in milliseconds with one chat, Qwen2.5-0.5B on one NVIDIA L4, 20 crashes per number. bf16 is how the model is stored and normally run. fp32 is slower and more exact:

| tokens in the chat | bf16, reread | bf16, backup | fp32, reread | fp32, backup |
|---:|---:|---:|---:|---:|
| 60 | 189 | 192 | 189 | 195 |
| 250 | 197 | 194 | 195 | 201 |
| 500 | 191 | 188 | 213 | 196 |
| 1,000 | 184 | 189 | 259 | 193 |
| 2,000 | 197 | 202 | 382 | 208 |
| 4,000 | 266 | 211 | 646 | 222 |
| 8,000 | 417 | 219 | 1417 | 257 |
| 16,000 | 812 | 245 | 3470 | 342 |

- **Finding the dead worker** takes about 157 ms of every pause, with or without a backup.
- **Speed:** with the backup on, the median tokens per second were 1.0% lower in the middle case (-0.7% to 3.1% across lengths).
- **First token:** at 16,000 tokens it comes 129 ms later in fp32 and 70 ms later in bf16, because the prompt is saved first.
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
| 0.5B, fp32, one L4 | 1,000 tokens | 3470 ms | 342 ms | 159 ms |
| 0.5B, bf16, one L4 | 4,000 tokens | 812 ms | 245 ms | 154 ms |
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

For short chats the backup does not help. Rereading takes one quick forward pass, and most of the pause is spent noticing that the worker died. The backup pays off with long chats, slower GPUs and bigger models, because rereading grows with the length of the chat and restoring grows far more slowly.

The price is CPU memory for as long as the chat lasts, a small amount of work per token, and a slightly later first token.

## Known limits

- **The router is a single point of failure.** If it dies, the log and the reply are gone.
- **One chat at a time**, on one machine. There is no batching. The backup does not survive a reboot.
- **A standby worker costs a full copy of the model** in GPU memory, or a second GPU.
- **A frozen worker takes longer to notice than a dead one**: 3 seconds without a heartbeat, or 60 seconds if only its main thread hangs.
- **Rereading can change a reply.** This happens in bf16 when two tokens are almost tied (see Random kills), and also applies whenever a damaged or missing backup forces a reread.
- **A worker stopped with SIGSTOP stays behind if the router is killed too.** Any other worker ends itself.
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
.venv/bin/python bench/report.py
```

The last command rebuilds the tables and charts from everything in `results/gpu`.
