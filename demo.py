"""Kill a worker in the middle of a reply and watch the other one finish it.

    python demo.py                   then run the printed kill command in another terminal
    python demo.py --kill-after 40   the demo sends the kill itself
"""
import argparse
import os
import shutil
import signal
from functools import partial

from tokenizers import Tokenizer

from secondwind.router import Router
from secondwind.shared_weights import shared_weights_dir
from secondwind.weights import load_model, model_dir

PROMPT = "The lighthouse keeper opened the logbook and began to write about the storm."
END_OF_TEXT = 151643
RESET, BOLD, DIM, RED, GREEN = "\033[0m", "\033[1m", "\033[2m", "\033[1;31m", "\033[1;32m"
WORKER_COLORS = ("\033[36m", "\033[33m")  # Text from one worker is cyan, from the other yellow.


class Screen:
    """Prints streamed text with word wrap, and events on lines of their own."""

    def __init__(self):
        self.width = min(shutil.get_terminal_size().columns, 90) - 2
        self.column, self.word, self.color = 0, "", ""

    def text(self, piece):
        for character in piece:
            if character.isspace():
                self.flush()
                if character == "\n" or self.column >= self.width:
                    self.newline()
                elif self.column:
                    print(" ", end="", flush=True)
                    self.column += 1
            else:
                self.word += character

    def flush(self):
        """Print the word collected so far, on a new line if it does not fit."""
        if self.column and self.column + len(self.word) > self.width:
            self.newline()
        if not self.column:
            print("  ", end="")
        print(f"{self.color}{self.word}{RESET}", end="", flush=True)
        self.column += len(self.word)
        self.word = ""

    def newline(self):
        print()
        self.column = 0

    def event(self, color, mark, message):
        if self.column or self.word:
            self.flush()
            self.newline()
            print()
        print(f"  {color}{mark} {message}{RESET}\n", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--kill-after", type=int, metavar="N", help="kill the active worker after N tokens")
    parser.add_argument("--no-backup", action="store_true", help="recover by rereading instead of from the KV backup")
    parser.add_argument("--check", action="store_true", help="repeat the reply without a crash and compare")
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(str(model_dir() / "tokenizer.json"))
    screen, streaming = Screen(), False

    def notify(message):
        if streaming and ("died" in message or "killing it" in message):
            screen.event(RED, "✖", message)

    print(f"\n  {BOLD}secondwind{RESET}  {DIM}one reply, two workers, one kill -9{RESET}\n\n  loading two workers...",
          end="", flush=True)
    with Router(partial(load_model, shared_weights_dir()), tokenizer=tokenizer, notify=notify,
                backup=not args.no_backup) as router:
        router.wait_ready()
        colors = {worker.pid: color for worker, color in zip(router.workers, WORKER_COLORS)}
        stream = router.stream_text(args.prompt, args.max_new_tokens, END_OF_TEXT)
        pieces = [next(stream)]
        active, streaming = router.active_pid, True
        print("\r" + " " * 40 + "\r", end="")
        for pid, color in colors.items():
            print(f"  {color}●{RESET} worker {pid}  {'writing' if pid == active else 'standby'}")
        if args.kill_after is None:
            print(f"\n  Kill it from another terminal:  {BOLD}kill -9 {active}{RESET}")
        print()
        screen.color = DIM
        screen.text(args.prompt)
        screen.flush()
        screen.color = colors[active]
        screen.text(pieces[0])
        crashes = 0
        for piece in stream:
            deaths = [death for death in router.deaths if death.was_active and death.pause is not None]
            if len(deaths) > crashes:
                crashes, death = len(deaths), deaths[-1]
                how = f"{death.restored} tokens restored, {death.reread} processed again"
                screen.event(GREEN, "✔", f"worker {router.active_pid} took over after {death.pause:.2f} s  ({how})")
                screen.color = colors.get(router.active_pid, WORKER_COLORS[0])
            screen.text(piece)
            pieces.append(piece)
            if len(pieces) == args.kill_after:
                os.kill(router.active_pid, signal.SIGKILL)
        screen.flush()
        streaming = False
        print(f"\n\n  {BOLD}Reply finished.{RESET} Workers killed on the way: {crashes}")
        if args.check:
            again = "".join(router.stream_text(args.prompt, args.max_new_tokens, END_OF_TEXT))
            same = again == "".join(pieces)
            print(f"  Same text as an uninterrupted reply: {f'{GREEN}yes' if same else f'{RED}NO'}{RESET}")
        print()


if __name__ == "__main__":
    main()
