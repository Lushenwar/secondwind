"""Find out where the time goes between SIGKILL and the router noticing it, and what notices it sooner.

    python bench/detect.py --output results/detect-cpu.json
    python bench/detect.py --device cuda --dtype bfloat16 --minutes 9 --output results/detect.json

Part 1, stages. A victim process sends a token and is SIGKILLed. This process watches, without
sleeping, everything that a dying process gives away. All times are ms after the kill was sent:
  ran_until    the victim's busy main thread wrote its last timestamp (only where it spins)
  lock         the kernel marked the robust lock of the main thread: it will never run again
  thread_file  end-of-file on a pipe held only by a small thread with its own file table. Only in the
               "file thread" cases: if that thread dies last, it unmaps the memory and the pipe closes early
  unmapped     a System V segment was detached: the address space is being taken down
  high_pipe    end-of-file on a pipe with a file number above all others
  pipe         end-of-file on the event pipe, which is what the router waits for
  exited       the pidfd is readable: the process can be reaped
  reaped       waitpid returned
  blind        no sign of death: the longest time that this process itself did not run while watching.
               A sign that appears after such a gap may have been there earlier
Part 2, late copies (cuda). A victim dies while its GPU copies to pinned shared memory. When does the
memory stop changing?
Part 3, takeover. Real workers write a chat; the writer is killed and the next one gets the request
as soon as the lock or the pipe says so. That shows whether an earlier signal also gives an earlier token.
The victims of one round start side by side, but are killed one at a time.
"""
import argparse
import ctypes
import faulthandler
import fcntl
import mmap
import multiprocessing
import os
import platform
import random
import select
import signal
import statistics
import tempfile
import threading
import time
from functools import partial
from multiprocessing.connection import wait
from multiprocessing.shared_memory import SharedMemory
from multiprocessing.sharedctypes import RawArray

if __name__ != "__mp_main__":  # Victims import this file too. A bare one must stay without torch.
    from common import add_common_arguments, describe, fixture_cases, gpu_memory, save, weights_dir
from secondwind.backup import BackupProcess, Free, Open
from secondwind.deathwatch import DeathWatch, hold, new_lock
from secondwind.protocol import Done, Failed, Ready, Request, Started, Token

context = multiprocessing.get_context("spawn")
libc = ctypes.CDLL(None, use_errno=True)
libc.shmat.restype = ctypes.c_void_p
CLONE_FILES, OWNER_DIED, IPC_CREAT, IPC_RMID, IPC_STAT = 0x400, 0x40000000, 0o1000, 0, 2
MB = 1 << 20
KILL_AFTER = 8

CPU_CASES = {
    "bare": {},
    "private 512 MB": {"private": 512},
    "private 1 GB": {"private": 1024},
    "mapped file 512 MB": {"file": 512},
    "shared memory 512 MB": {"shared": 512},
    "32 threads": {"threads": 32},
    "500 open files": {"files": 500},
    "file thread, 512 MB": {"private": 512, "file_thread": True},
}
CUDA_CASES = {
    "torch only": {"torch": True},
    "cuda context": {"gpu": 1},
    "cuda, private 4 GB": {"gpu": 1, "private": 4096},
    "cuda, 4 GB on the GPU": {"gpu": 4096},
    "cuda, 400 MB pinned": {"gpu": 1, "pinned": 400},
    "cuda, 2 GB pinned": {"gpu": 1, "pinned": 2048},
    "cuda, GPU busy": {"gpu": 1, "busy": True},
    "cuda, file thread": {"gpu": 1, "file_thread": True},
}


class Probes:
    """What a victim holds so that its death can be watched. Made by the parent, taken up by the victim."""

    def __init__(self):
        self.lock, self.stamps = new_lock(), RawArray("d", 2)
        self.thread_read, self.thread_write = context.Pipe(duplex=False)
        self.high_read, self.high_write = context.Pipe(duplex=False)
        self.segment = libc.shmget(0, 4096, IPC_CREAT | 0o600)

    def for_victim(self):
        return self.lock, self.stamps, self.thread_write, self.high_write, self.segment

    def victim_started(self):
        self.thread_write.close()
        self.high_write.close()

    def attached(self):
        status = (ctypes.c_long * 32)()
        libc.shmctl(self.segment, IPC_STAT, status)
        return status[11]  # shm_nattch on 64-bit Linux

    def close(self):
        self.thread_read.close()
        self.high_read.close()
        libc.shmctl(self.segment, IPC_RMID, None)


def take_up(lock, stamps, thread_pipe, high_pipe, segment, file_thread=False):
    """In the victim, before CUDA opens any file."""
    faulthandler.dump_traceback_later(30, exit=True)  # A victim that hangs here must not cost a paid run.
    own = threading.Event()

    def hold_file():
        # From here on this thread has a private file table, with nothing in it but one pipe end.
        if libc.unshare(CLONE_FILES) == 0:
            os.closerange(0, thread_pipe.fileno())
            os.closerange(thread_pipe.fileno() + 1, 4096)
        own.set()
        threading.Event().wait()

    if file_thread:
        threading.Thread(target=hold_file, daemon=True).start()
        own.wait()
    thread_pipe.close()
    fcntl.fcntl(high_pipe.fileno(), fcntl.F_DUPFD_CLOEXEC, 900)
    high_pipe.close()
    libc.shmat(segment, None, 0)
    hold(lock)
    faulthandler.cancel_dump_traceback_later()


def synthetic(case, probes, events, folder):
    take_up(*probes, file_thread="file_thread" in case)
    keep = []
    if "private" in case:
        memory = mmap.mmap(-1, case["private"] * MB, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        for offset in range(0, len(memory), 4096):
            memory[offset] = 1
        keep.append(memory)
    if "file" in case or "shared" in case:
        path = "/dev/shm" if "shared" in case else folder
        file = tempfile.TemporaryFile(dir=path)
        size = case.get("file", case.get("shared")) * MB
        os.posix_fallocate(file.fileno(), 0, size)
        memory = mmap.mmap(file.fileno(), size)
        for offset in range(0, size, 4096):
            memory[offset]
        keep += [file, memory]
    for _ in range(case.get("threads", 0)):
        threading.Thread(target=threading.Event().wait, daemon=True).start()
    keep += [open("/dev/null") for _ in range(case.get("files", 0))]
    work = None
    if "torch" in case or "gpu" in case:
        import torch
    if "gpu" in case:
        keep.append(torch.ones(case["gpu"] * MB, dtype=torch.uint8, device="cuda"))
        if "pinned" in case:
            size = case["pinned"] * MB
            shm = SharedMemory(create=True, size=size)
            shm.unlink()  # Our mapping stays until we die, and nothing is left behind afterwards.
            tensor = torch.frombuffer(shm.buf, dtype=torch.uint8)
            tensor.fill_(1)
            if int(torch.cuda.cudart().cudaHostRegister(tensor.data_ptr(), size, 0)):
                raise RuntimeError("cudaHostRegister failed")
            keep += [shm, tensor]
        if "busy" in case:
            matrix = torch.rand(6000, 6000, device="cuda")

            def work():
                nonlocal matrix
                matrix = (matrix @ matrix).clamp(0, 1)
        torch.cuda.synchronize()
    events.send("ready")
    while probes[1][1] == 0:  # The parent says when it is our turn.
        time.sleep(0.001)
    for _ in range(20 if work else 0):
        work()
    events.send(("token", time.monotonic()))
    stamps = probes[1]
    while True:
        stamps[0] = time.monotonic()


def watch(process, probes, events, file_thread, timeout=20):
    """Kill the victim and record when each sign of its death appears, in ms after the kill."""
    pidfd = os.pidfd_open(process.pid)
    signs = {"thread_file": probes.thread_read.fileno(), "high_pipe": probes.high_read.fileno(),
             "pipe": events.fileno(), "exited": pidfd}
    if not file_thread:
        del signs["thread_file"]
    polls = {}
    for name, file in signs.items():
        polls[name] = select.poll()
        polls[name].register(file, select.POLLIN)
    word = ctypes.cast(probes.lock, ctypes.POINTER(ctypes.c_uint32))
    seen = {}
    sent = time.monotonic()
    os.kill(process.pid, signal.SIGKILL)
    seen["kill_returned"] = time.monotonic()
    looked, blind = seen["kill_returned"], seen["kill_returned"] - sent
    while time.monotonic() - sent < timeout:
        now = time.monotonic()
        blind, looked = max(blind, now - looked), now
        if "lock" not in seen and word[0] & OWNER_DIED:
            seen["lock"] = time.monotonic()
        if "unmapped" not in seen and probes.attached() == 0:
            seen["unmapped"] = time.monotonic()
        for name in list(polls):
            if polls[name].poll(0):
                seen[name] = time.monotonic()
                del polls[name]
        if "exited" in seen:
            process.join()
            seen["reaped"] = time.monotonic()
            seen.setdefault("unmapped", seen["exited"])
            if "pipe" in seen:
                break
    os.close(pidfd)
    row = {name: 1000 * (at - sent) for name, at in seen.items()}
    row["blind"] = 1000 * blind
    if probes.stamps[0]:
        row["ran_until"] = 1000 * (probes.stamps[0] - sent)
    return row


def stage_round(names, cases, folder):
    victims = []
    for name in names:
        probes, (events, child_events) = Probes(), context.Pipe(duplex=False)
        process = context.Process(target=synthetic, args=(cases[name], probes.for_victim(), child_events, folder), daemon=True)
        process.start()
        child_events.close()
        probes.victim_started()
        victims.append((name, process, probes, events))
    rows = []
    try:
        for _, _, _, events in victims:
            events.recv()
        for name, process, probes, events in victims:
            probes.stamps[1] = 1
            sent = events.recv()[1]
            received = time.monotonic()
            rows.append({"case": name, "token_to_router": 1000 * (received - sent), **watch(process, probes, events, "file_thread" in cases[name])})
    finally:
        for _, process, probes, events in victims:
            process.kill()
            process.join()
            probes.close()
            events.close()
    return rows


def copier(name, size, lock, events):
    import torch
    hold(lock)
    shm = SharedMemory(name, track=False)
    target = torch.frombuffer(shm.buf, dtype=torch.uint8)
    if int(torch.cuda.cudart().cudaHostRegister(target.data_ptr(), size, 0)):
        raise RuntimeError("cudaHostRegister failed")
    source = torch.full((size,), 7, dtype=torch.uint8, device="cuda")
    torch.cuda.synchronize()
    target.copy_(source, non_blocking=True)
    events.send("copying")
    time.sleep(60)


def late_copy(gigabytes):
    """How long the GPU of a killed process goes on writing to shared memory, seen from outside."""
    size = gigabytes << 30
    shm, lock, (events, child_events) = SharedMemory(create=True, size=size), new_lock(), context.Pipe(duplex=False)
    shm.buf[:] = bytes(1) * size
    process = context.Process(target=copier, args=(shm.name, size, lock, child_events), daemon=True)
    process.start()
    child_events.close()
    samples, word = range(0, size, 4 * MB), ctypes.cast(lock, ctypes.POINTER(ctypes.c_uint32))
    try:
        events.recv()
        sent = time.monotonic()
        process.kill()
        row, landed, last = {"gigabytes": gigabytes}, 0, 0
        while time.monotonic() - sent < 3:
            now = 1000 * (time.monotonic() - sent)
            dead, closed = bool(word[0] & OWNER_DIED), events.poll(0)
            landed = sum(shm.buf[offset] == 7 for offset in samples)
            if dead and "lock" not in row:
                row.update(lock=now, landed_at_lock=landed / len(samples))
            if closed and "pipe" not in row:
                row.update(pipe=now, landed_at_pipe=landed / len(samples))
            if landed != last:
                row["last_change"], last = 1000 * (time.monotonic() - sent), landed
        row["landed_in_the_end"] = landed / len(samples)
        return [row]
    finally:
        process.kill()
        process.join()
        events.close()
        shm.close()
        shm.unlink()


def real_worker(load, commands, events, heartbeat, probes):
    from secondwind.worker import serve
    take_up(*probes)
    serve(load, commands, events, heartbeat)


class RealWorker:
    def __init__(self, load):
        from secondwind.heartbeat import new_heartbeat
        commands, self.commands = context.Pipe(duplex=False)
        self.events, events = context.Pipe(duplex=False)
        self.probes = Probes()
        self.heartbeat = new_heartbeat()  # Kept here: shared memory without an owner is given to the next worker.
        self.process = context.Process(target=real_worker, daemon=True,
                                       args=(load, commands, events, self.heartbeat, self.probes.for_victim()))
        self.process.start()
        commands.close()
        events.close()
        self.probes.victim_started()

    def close(self):
        self.process.kill()
        self.process.join()
        self.commands.close()
        self.events.close()
        self.probes.close()


def receive(worker):
    message = worker.events.recv()
    if isinstance(message, Failed):
        raise RuntimeError(message.reason)
    return message


def takeover(first, second, spec, owner, prompt, mode, by, name):
    """Kill `first` after KILL_AFTER tokens, give the chat to `second`, and time every step."""
    limit, backup = KILL_AFTER + 24, None  # Enough that the chat is not over before the kill arrives.
    if mode == "backup":
        backup = owner.call(Open(name, spec, len(prompt) + limit - 1)).name
        if backup is None:
            raise RuntimeError("No shared memory for the backup")
    first.commands.send(Request(name, 1, prompt, [], limit, None, backup))
    tokens = []
    while len(tokens) < KILL_AFTER:
        message = receive(first)
        if isinstance(message, Token):
            last_token_at = time.monotonic()
            tokens.append(message.token_id)
    watch = DeathWatch(first.probes.lock)
    os.kill(first.process.pid, signal.SIGKILL)
    seen, waiting, resumed_at = {}, {"lock": watch, "pipe": first.events, "exited": first.process.sentinel}, None
    sent, done = None, False
    while waiting or not done:
        for ready in wait([*waiting.values(), *([second.events] if sent else [])], timeout=20) or [None]:
            now = time.monotonic()
            if ready is None:
                raise RuntimeError(f"Nothing happened for 20 s: {seen}, {done}")
            if ready is second.events:
                message = receive(second)
                if isinstance(message, Started):
                    seen["started"] = now
                elif isinstance(message, Token):
                    seen.setdefault("resumed", now)
                    tokens.append(message.token_id)
                done |= isinstance(message, Done)
                continue
            sign = next(sign for sign, source in waiting.items() if source is ready)
            if sign == "pipe":
                try:
                    message = receive(first)
                    if isinstance(message, Token) and sent is None:
                        tokens.append(message.token_id)
                        last_token_at = now
                    continue
                except EOFError:
                    pass
            seen[sign] = now
            del waiting[sign]
        if sent is None and by in seen:
            while by == "lock" and first.events.poll(0):  # Everything it sent is already in the pipe.
                try:
                    message = receive(first)
                except EOFError:
                    break
                if isinstance(message, Token):
                    tokens.append(message.token_id)
            sent = time.monotonic()
            second.commands.send(Request(name, 2, prompt, tokens[:], limit, None, backup))
    watch.close()
    if backup:
        owner.call(Free(backup))
    if len(tokens) != limit:
        raise SystemExit(f"{len(tokens)} tokens instead of {limit}")
    row = {"by": by, "mode": mode, "length": len(prompt) + KILL_AFTER}
    return {**row, **{key: 1000 * (at - last_token_at) for key, at in seen.items()}, "sent": 1000 * (sent - last_token_at)}


def takeover_round(load, trials, device, vocabulary):
    """One more worker than crashes: each worker takes over from the one before, then dies itself."""
    owner = BackupProcess()
    before = gpu_memory() if device != "cpu" else None
    workers = [RealWorker(load) for _ in range(len(trials) + 1)]
    rows, text = [], fixture_cases()[-1]["prompt_ids"]
    try:
        for worker in workers:
            message = worker.events.recv()
            assert isinstance(message, Ready)
        loaded = gpu_memory() if device != "cpu" else None
        for number, (by, mode, length) in enumerate(trials):
            prompt = [token % vocabulary for token in (text * (length // len(text) + 1))[:length - KILL_AFTER]]
            rows.append(takeover(workers[number], workers[number + 1], message.spec, owner, prompt, mode, by, f"chat-{number}"))
            print(rows[-1], flush=True)
        if loaded is not None:
            rows[0]["gpu_mb_per_worker"] = (loaded - before) / len(workers)
        return rows
    finally:
        for worker in workers:
            worker.close()
        owner.stop()


def summarize(result):
    def middle(rows, key):
        values = [row[key] for row in rows if key in row]
        return f"{statistics.median(values):9.2f}" if values else "        -"

    keys = ["token_to_router", "ran_until", "lock", "thread_file", "unmapped", "high_pipe", "pipe", "exited", "reaped", "blind"]
    lines = ["median ms after the kill (token_to_router: before it)", " " * 26 + "".join(f"{key[:9]:>10}" for key in keys)]
    for case in dict.fromkeys(row["case"] for row in result["stages"]):
        rows = [row for row in result["stages"] if row["case"] == case]
        lines.append(f"{case:22} {len(rows):3}" + "".join(" " + middle(rows, key) for key in keys))
    if result["late_copies"]:
        lines.append("late copies: " + "; ".join(str({key: round(value, 2) for key, value in row.items()}) for row in result["late_copies"]))
    keys = ["lock", "pipe", "exited", "sent", "started", "resumed"]
    lines += ["real workers, median ms after the last token", " " * 30 + "".join(f"{key:>10}" for key in keys)]
    for kind in sorted({(row["length"], row["mode"], row["by"]) for row in result["takeovers"]}):
        rows = [row for row in result["takeovers"] if (row["length"], row["mode"], row["by"]) == kind]
        lines.append(f"{kind[0]:6} {kind[1]:6} by {kind[2]:4} {len(rows):6}  " + "".join(" " + middle(rows, key) for key in keys))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--takeovers", type=int, default=6, help="crashes per signal, mode and length")
    parser.add_argument("--lengths", type=int, nargs="+", default=[60, 4000])
    parser.add_argument("--late-gb", type=int, default=4)
    parser.add_argument("--side-by-side", type=int, default=4, help="processes that start together")
    parser.add_argument("--minutes", type=float, default=9, help="start nothing new after this time")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tiny", action="store_true", help="a tiny random model, to try the script")
    args = parser.parse_args()
    started, rng, cuda = time.monotonic(), random.Random(args.seed), args.device != "cpu"
    late, takeovers, stages = [], [], []
    result = {**describe(args), "kernel": platform.release(), "cores": os.cpu_count(), "seed": args.seed,
              "stages": stages, "late_copies": late, "takeovers": takeovers}

    def in_time(share):
        return time.monotonic() - started < 60 * args.minutes * share

    def attempt(round, *arguments):
        """One broken round is noted and left out. The others still count."""
        try:
            return round(*arguments)
        except (EOFError, OSError, RuntimeError) as error:
            result.setdefault("problems", []).append(f"{round.__name__}: {type(error).__name__}: {error}")
            print("PROBLEM", result["problems"][-1], flush=True)
            return []

    def done(what):
        result["seconds"] = round(time.monotonic() - started, 1)
        save(result, args.output)
        print(f"{result['seconds']:.0f} s: {what}", flush=True)

    if args.tiny:
        from tiny import make_varied_model as load
    else:
        import torch
        from secondwind.weights import checksum, load_model, weight_files
        path = weights_dir(args)
        checksum(weight_files(path))
        load = partial(load_model, path, device=args.device, dtype=getattr(torch, args.dtype))
    trials = [(by, mode, length) for by in ("lock", "pipe") for mode in ("reread", "backup") for length in args.lengths]
    trials *= args.takeovers
    rng.shuffle(trials)
    size = args.side_by_side - 1 if cuda or args.tiny else 1  # Two real models are all that a laptop holds.
    rounds = [trials[start:start + size] for start in range(0, len(trials), size)]
    # The takeovers decide, so they come first. The stages explain them and get what is left of the time.
    for number, some in enumerate(rounds, 1):
        if not in_time(0.6):
            break
        takeovers += attempt(takeover_round, load, some, args.device, 256 if args.tiny else 1 << 30)
        done(f"takeovers, round {number} of {len(rounds)}")
    if cuda:
        for _ in range(3):
            late += attempt(late_copy, args.late_gb)
            done(f"late copies {late[-1:]}")
    cases = {**CPU_CASES, **(CUDA_CASES if cuda else {"torch only": CUDA_CASES["torch only"]})}
    names = [name for _ in range(args.repeats) for name in rng.sample(list(cases), len(cases))]
    with tempfile.TemporaryDirectory() as folder:
        while names and in_time(1):
            some, names = names[:args.side_by_side], names[args.side_by_side:]
            stages += attempt(stage_round, some, cases, folder)
            done(f"stages, {len(stages)} deaths, {len(names)} to go")
    result.update(complete=not names, takeovers_wanted=len(trials))
    done("finished")
    print(summarize(result))


if __name__ == "__main__":
    main()
