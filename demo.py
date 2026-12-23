"""Kill a worker in the middle of a reply and watch the other one finish it.

    python demo.py                   then run the printed kill command in another terminal
    python demo.py --kill-after 40   the demo sends the kill itself
"""
import argparse
import os
import signal
from functools import partial

from tokenizers import Tokenizer

from secondwind.router import Router
from secondwind.shared_weights import shared_weights_dir
from secondwind.weights import load_model, model_dir

PROMPT = "The lighthouse keeper opened the logbook and began to write about the storm."
END_OF_TEXT = 151643
YELLOW, DIM, RESET = "\033[1;33m", "\033[2m", "\033[0m"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument("--kill-after", type=int, metavar="N", help="kill the active worker after N tokens")
    parser.add_argument("--no-backup", action="store_true", help="recover by rereading instead of from the KV backup")
    parser.add_argument("--check", action="store_true", help="repeat the reply without a crash and compare")
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(str(model_dir() / "tokenizer.json"))
    streaming = False

    def notify(message):
        print(f"\n{YELLOW}[{message}]{RESET}" if streaming else f"{DIM}{message}{RESET}", flush=True)

    print("Starting two workers...")
    with Router(partial(load_model, shared_weights_dir()), tokenizer=tokenizer, notify=notify,
                backup=not args.no_backup) as router:
        router.wait_ready()
        stream = router.stream_text(args.prompt, args.max_new_tokens, END_OF_TEXT)
        pieces = [next(stream)]
        active = router.active_pid
        standby = next(worker.pid for worker in router.workers if worker.pid != active)
        print(f"\n  active  worker {active}\n  standby worker {standby}")
        print(f"\n  To crash the active one:  {YELLOW}kill -9 {active}{RESET}\n")
        print(f"{DIM}{args.prompt}{RESET}{pieces[0]}", end="", flush=True)
        streaming = True
        for piece in stream:
            pieces.append(piece)
            print(piece, end="", flush=True)
            if len(pieces) == args.kill_after:
                os.kill(router.active_pid, signal.SIGKILL)
        streaming = False

        crashes = [death for death in router.deaths if death.was_active]
        print("\n")
        for death in crashes:
            if death.pause is not None:
                print(f"Worker {death.pid} died after {death.logged} tokens. The reply paused for {death.pause:.2f} s, "
                      f"with {death.restored} tokens restored and {death.reread} processed again.")
        if not crashes:
            print("No worker died during the reply.")
        router.wait_ready()
        print(f"Workers now: {', '.join(str(worker.pid) for worker in router.workers)}")
        if args.check:
            again = "".join(router.stream_text(args.prompt, args.max_new_tokens, END_OF_TEXT))
            print("Same text as an uninterrupted reply:", "yes" if again == "".join(pieces) else "NO")


if __name__ == "__main__":
    main()
