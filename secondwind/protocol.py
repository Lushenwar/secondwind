"""Messages between the router and its workers, and the router's token log."""
from typing import NamedTuple

MAX_CHATS = 16  # chats one worker serves at the same time
KV_POSITIONS = MAX_CHATS * 16384  # chats x longest chat: what one worker's KV cache may grow to


class Request(NamedTuple):
    """Router to worker: write the rest of a reply. `logged` is what the user already has.

    It may be sent while the worker writes other chats. The worker starts chats in the order they arrive.
    """
    request_id: str
    attempt: int
    prompt_ids: list
    logged: list
    max_new_tokens: int
    stop_id: int | None
    backup: str | None = None  # name of the chat's KV backup


class Cancel(NamedTuple):
    """Router to worker: nobody reads this chat any more. Drop it without an answer.

    Unknown or finished chats are ignored: the reply may have ended while this was on its way.
    """
    request_id: str
    attempt: int


class Ready(NamedTuple):
    """Worker to router: the model is loaded. `spec` describes its KV cache for the backup."""
    pid: int
    spec: dict | None


class Started(NamedTuple):
    """Worker to router: this many positions came from the backup. If none did, `note` says why."""
    request_id: str
    attempt: int
    restored: int
    note: str


class Token(NamedTuple):
    request_id: str
    attempt: int
    index: int
    token_id: int


class Done(NamedTuple):
    """The attempt is over. `count` is the reply length, including tokens from earlier attempts."""
    request_id: str
    attempt: int
    count: int


class Failed(NamedTuple):
    """The request itself is bad (for example, too long). The worker and its other chats go on."""
    request_id: str
    attempt: int
    reason: str


class Reply:
    """The log of one reply: the only record of what the user has been sent."""

    def __init__(self, request_id, prompt_ids, max_new_tokens, stop_id=None):
        self.request_id = request_id
        self.prompt_ids = list(prompt_ids)
        self.max_new_tokens = max_new_tokens
        self.stop_id = stop_id
        self.attempt = 0
        self.tokens = []

    def next_request(self, backup=None):
        """Start a new attempt. From now on, messages from earlier attempts are stale."""
        self.attempt += 1
        return Request(self.request_id, self.attempt, self.prompt_ids, list(self.tokens),
                       self.max_new_tokens, self.stop_id, backup)

    @property
    def capacity(self):
        """KV positions the whole chat needs. The last token is never processed."""
        return len(self.prompt_ids) + self.max_new_tokens - 1

    def is_current(self, message):
        return message.request_id == self.request_id and message.attempt == self.attempt

    def accept(self, token):
        """Log the token and return True, or return False if it is late or repeated."""
        if not self.is_current(token) or token.index < len(self.tokens):
            return False
        if token.index > len(self.tokens) or self.complete:
            raise RuntimeError(f"Worker sent token {token.index}, expected {len(self.tokens)}")
        self.tokens.append(token.token_id)
        return True

    @property
    def complete(self):
        return (len(self.tokens) == self.max_new_tokens
                or bool(self.tokens) and self.tokens[-1] == self.stop_id)
