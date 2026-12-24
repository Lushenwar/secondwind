"""Kill a worker in the middle of a reply and watch the other one finish it.

    python demo.py                   then run the printed kill command in another terminal
    python demo.py --kill-after 40   the demo sends the kill itself
    python demo.py --chats 8         eight replies at once, all moved to the other worker
"""
import argparse
import os
import shutil
import signal
import sys
import time
from functools import partial

from tokenizers import Tokenizer

from secondwind.detokenizer import IncrementalDecoder
from secondwind.protocol import MAX_CHATS
from secondwind.router import Router
from secondwind.shared_weights import shared_weights_dir
from secondwind.weights import load_model, model_dir

PROMPT = "The lighthouse keeper opened the logbook and began to write about the storm."
MORE_PROMPTS = (
    "The recipe for a good tomato soup starts with",
    "In the year 2150, the first city on Mars",
    "The most common mistake when learning chess is",
    "Dear neighbour, I am writing to you because",
    "The history of the bicycle began when",
    "To repair a leaking tap, first",
    "The old train left the station and",
    "Bees are important for farming because",
    "On the first day of school, the teacher",
    "The deepest part of the ocean is",
    "A computer remembers things by",
    "When the snow melted, the village found",
    "The three rules of our workshop are",
    "Coffee was first grown in",
    "The detective looked at the empty safe and",
)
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


class Board:
    """One line per chat, drawn again in place: who writes it, how far it is, and its latest words."""

    def __init__(self, chats, prompts, tokenizer, colors):
        self.width = min(shutil.get_terminal_size().columns, 110) - 2
        self.colors, self.lines_drawn, self.drawn_at = colors, 0, 0.0
        self.live = sys.stdout.isatty()
        self.chats = chats
        self.decoders = {chat: IncrementalDecoder(tokenizer) for chat in chats}
        self.texts = dict(zip(chats, prompts))
        self.writers = dict.fromkeys(chats)

    def add(self, chat, token, writer):
        self.texts[chat] += self.decoders[chat].push(token)
        self.writers[chat] = writer
        if self.live and time.monotonic() - self.drawn_at > 0.05:
            self.draw()

    def finish(self):
        for chat in self.chats:
            self.texts[chat] += self.decoders[chat].finish()
        self.draw()

    def draw(self):
        if self.lines_drawn:
            print(f"\033[{self.lines_drawn}A", end="")
        for number, chat in enumerate(self.chats, 1):
            state = f"{RED}✖{RESET}" if chat.error else f"{GREEN}✔{RESET}" if chat.done else " "
            room = self.width - 14
            words = " ".join(self.texts[chat].split())
            words = words if len(words) <= room else "…" + words[1 - room:]
            color = self.colors.get(self.writers[chat], WORKER_COLORS[0])
            print(f"\r  {DIM}{number:2}{RESET} {state} {len(chat.tokens):4}  {color}{words}{RESET}\033[K")
        self.lines_drawn, self.drawn_at = len(self.chats), time.monotonic()
        sys.stdout.flush()

    def event(self, color, mark, message):
        """Leave the board as it is, print a line, and go on with a new board below."""
        self.draw()
        print(f"\n  {color}{mark} {message}{RESET}\n", flush=True)
        self.lines_drawn = 0


def many_chats(args, tokenizer):
    """Write several replies at once, kill their worker, and show all of them go on."""
    prompts = [args.prompt, *MORE_PROMPTS][:args.chats]
    board = None

    def notify(message):
        if board is not None and ("died" in message or "killing it" in message):
            board.event(RED, "✖", message)

    print(f"\n  {BOLD}secondwind{RESET}  {DIM}{args.chats} replies, two workers, one kill -9{RESET}\n\n"
          "  loading two workers...", end="", flush=True)
    with Router(partial(load_model, shared_weights_dir()), tokenizer=tokenizer, notify=notify,
                backup=not args.no_backup) as router:
        router.wait_ready()

        def submit():
            return [router.submit(tokenizer.encode(prompt).ids, args.max_new_tokens, END_OF_TEXT)
                    for prompt in prompts]

        colors = {worker.pid: color for worker, color in zip(router.workers, WORKER_COLORS)}
        chats = submit()
        active = router.active_pid
        print("\r" + " " * 40 + "\r", end="")
        for pid, color in colors.items():
            print(f"  {color}●{RESET} worker {pid}  {f'writing {args.chats} chats' if pid == active else 'standby'}")
        if args.kill_after is None:
            print(f"\n  Kill it from another terminal:  {BOLD}kill -9 {active}{RESET}")
        print()
        board = Board(chats, prompts, tokenizer, colors)
        shown, count, killed = 0, 0, False
        for chat, token in router.interleave(chats):
            board.add(chat, token, router.active_pid)
            count += 1
            if args.kill_after is not None and not killed and count >= args.kill_after * args.chats:
                os.kill(router.active_pid, signal.SIGKILL)
                killed = True
            crashes = [death for death in router.deaths if death.was_active]
            if len(crashes) > shown and all(chat.recovery is None for chat in chats if not chat.done):
                shown = len(crashes)
                pauses = [recovery.pause for recovery in crashes[-1].recoveries if recovery.pause is not None]
                if pauses:
                    board.event(GREEN, "✔", f"worker {router.active_pid} took over {len(pauses)} chats,"
                                            f" the slowest after {max(pauses):.2f} s")
        board.finish()
        board, crashes = None, sum(death.was_active for death in router.deaths)
        failed = [chat for chat in chats if chat.error]
        print(f"\n  {BOLD}{len(chats) - len(failed)} of {len(chats)} replies finished.{RESET}"
              f" Workers killed on the way: {crashes}")
        for chat in failed:
            print(f"  {RED}✖ {chat.error}{RESET}")
        if args.check:
            again = [list(chat) for chat in submit()]
            same = again == [chat.tokens for chat in chats]
            print(f"  Same replies as without a crash: {f'{GREEN}yes' if same else f'{RED}NO'}{RESET}")
        print()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--kill-after", type=int, metavar="N", help="kill the active worker after N tokens (per chat)")
    parser.add_argument("--chats", type=int, default=1, metavar="N", help=f"write N replies at once, up to {MAX_CHATS}")
    parser.add_argument("--no-backup", action="store_true", help="recover by rereading instead of from the KV backup")
    parser.add_argument("--check", action="store_true", help="repeat the reply without a crash and compare")
    args = parser.parse_args()
    if not 1 <= args.chats <= MAX_CHATS:
        parser.error(f"--chats must be between 1 and {MAX_CHATS}")

    tokenizer = Tokenizer.from_file(str(model_dir() / "tokenizer.json"))
    if args.chats > 1:
        return many_chats(args, tokenizer)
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
