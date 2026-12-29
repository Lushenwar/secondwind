"""An HTTP server with the chat completions API of OpenAI: a reply goes on when its worker is killed.

    python -m secondwind.server [--port 8000] [--no-backup]

The router may only be used by one thread. That thread takes new and cancelled chats from a queue, and
puts the tokens of each chat into a queue of its own. Every connection has a thread that checks the
request, reads that queue and writes to the client, so a slow client holds up nobody else.
"""
import argparse
import json
import os
import queue
import re
import select
import signal
import socketserver
import sys
import threading
import time
import traceback
import uuid
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tokenizers import Tokenizer

from secondwind.detokenizer import IncrementalDecoder
from secondwind.protocol import KV_POSITIONS, MAX_CHATS
from secondwind.router import ReplyFailed, Router
from secondwind.shared_weights import shared_weights_dir
from secondwind.weights import load_model, model_dir

HOST = "127.0.0.1"
MODEL = "Qwen2.5-0.5B"
STOP_IDS = (151645, 151643)  # <|im_end|>, <|endoftext|>
CONTEXT = KV_POSITIONS // MAX_CHATS  # So 16 chats can always be written together, however long they are.

MAX_BODY = 1 << 20
DEFAULT_TOKENS = 512
READ_TIMEOUT = 10.0  # seconds without a byte of a request, or between two requests, until we hang up
SEND_TIMEOUT = 60.0  # seconds until we give up on a client that does not read
LOOK_EVERY = 0.25    # seconds between looks at whether a client that waits is still there
LINGER = 2.0         # seconds for a client to stop sending a request that was refused before it was read

DEFAULT_SYSTEM = "You are a helpful assistant."
ROLES = {"system": "system", "developer": "system", "user": "user", "assistant": "assistant"}
# Replies are always greedy, so these may only have the value that changes nothing.
GREEDY = {"temperature": 0, "top_p": 1, "n": 1, "presence_penalty": 0, "frequency_penalty": 0}
FIELDS = {"model", "messages", "max_completion_tokens", "max_tokens", "stream", "stream_options", "user",
          "ignore_eos", *GREEDY}
ROUTES = {"/v1/chat/completions": "POST", "/v1/models": "GET", "/health": "GET"}


class ApiError(Exception):
    def __init__(self, status, message, param=None, code=None):
        super().__init__(message)
        self.status, self.param, self.code = status, param, code

    @property
    def body(self):
        kind = ("server_error" if self.status >= 500 else
                "rate_limit_error" if self.status == 429 else "invalid_request_error")
        return {"error": {"message": str(self), "type": kind, "param": self.param, "code": self.code}}


class ClientLeft(ConnectionError):
    pass


# --- Requests -----------------------------------------------------------------------------------

def without_nulls(fields):
    return {name: value for name, value in fields.items() if value is not None}


def is_integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def parse_json(body):
    def refuse(constant):
        raise ValueError(f"{constant} is not JSON")

    try:
        request = json.loads(body.decode("utf-8"), parse_constant=refuse)
    except (ValueError, RecursionError):
        raise ApiError(400, "The body is not valid JSON") from None
    if not isinstance(request, dict):
        raise ApiError(400, "The body must be a JSON object")
    return without_nulls(request)


def text_of(content):
    """The text of a message, which is a string or a list of text parts."""
    if isinstance(content, list):
        for part in content:
            if (not isinstance(part, dict) or part.get("type") != "text" or not isinstance(part.get("text"), str)
                    or without_nulls(part).keys() != {"type", "text"}):
                raise ApiError(400, "Only text is supported: a part must be {\"type\": \"text\", \"text\": ...}",
                               "messages")
        content = "".join(part["text"] for part in content)
    if not isinstance(content, str):
        raise ApiError(400, "The content of a message must be a string or a list of text parts", "messages")
    try:
        content.encode("utf-8")
    except UnicodeEncodeError:  # JSON can hold half of a surrogate pair, which is no text.
        raise ApiError(400, "The content of a message is not valid Unicode", "messages") from None
    return content


def parse_messages(messages):
    """Return [(role, text)] with the roles of the prompt format."""
    if not isinstance(messages, list) or not messages:
        raise ApiError(400, "messages must be a nonempty list", "messages")
    parsed = []
    for message in messages:
        if not isinstance(message, dict):
            raise ApiError(400, "Each message must be an object", "messages")
        message = without_nulls(message)
        for name in message.keys() - {"role", "content"}:
            raise ApiError(400, f"Messages may only have a role and a content, not {name!r}", "messages")
        role = message.get("role")
        if not isinstance(role, str) or role not in ROLES:
            raise ApiError(400, f"The role of a message must be one of: {', '.join(ROLES)}", "messages")
        parsed.append((ROLES[role], text_of(message.get("content"))))
    return parsed


def check_fields(request, model):
    """Refuse everything that would not be done as asked. Messages and lengths are checked later."""
    if "model" not in request:
        raise ApiError(400, "model is missing", "model")
    if not isinstance(request["model"], str):
        raise ApiError(400, "model must be a string", "model")
    if request["model"] != model:
        raise ApiError(404, f"There is no model {request['model']!r} here, only {model!r}", "model", "model_not_found")
    for name in request:
        if name not in FIELDS:
            raise ApiError(400, f"{name} is not supported", name)
    for name, neutral in GREEDY.items():
        value = request.get(name, neutral)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value != neutral:
            raise ApiError(400, f"{name} must be {neutral} or missing: only greedy replies are supported", name)
    for name in ("max_completion_tokens", "max_tokens"):
        if name in request and not (is_integer(request[name]) and request[name] >= 1):
            raise ApiError(400, f"{name} must be an integer of at least 1", name)
    if "max_completion_tokens" in request and "max_tokens" in request:
        raise ApiError(400, "Give either max_completion_tokens or max_tokens, not both", "max_tokens")
    for name in ("stream", "ignore_eos"):
        if not isinstance(request.get(name, False), bool):
            raise ApiError(400, f"{name} must be true or false", name)
    if "stream_options" in request:
        options = request["stream_options"]
        if not request.get("stream"):
            raise ApiError(400, "stream_options needs stream to be true", "stream_options")
        if not isinstance(options, dict):
            raise ApiError(400, "stream_options must be an object", "stream_options")
        options = without_nulls(options)
        if options.keys() - {"include_usage"} or not isinstance(options.get("include_usage", False), bool):
            raise ApiError(400, "stream_options may only have include_usage, true or false", "stream_options")
    if not isinstance(request.get("user", ""), str):
        raise ApiError(400, "user must be a string", "user")


class ChatFormat:
    """Writes messages as Qwen's chat template does. Content can never become a control token."""

    def __init__(self, tokenizer):
        self._start, self._end = (tokenizer.token_to_id(token) for token in ("<|im_start|>", "<|im_end|>"))
        if self._start is None or self._end is None:
            raise ValueError("The tokenizer needs the tokens <|im_start|> and <|im_end|>")
        # A copy that does not know any added token reads "<|im_end|>" as ordinary characters.
        plain = json.loads(tokenizer.to_str())
        plain["added_tokens"], plain["truncation"], plain["padding"] = [], None, None
        self._plain = Tokenizer.from_str(json.dumps(plain))

    def _encode(self, text):
        # Unlike `encode`, this one lets other threads run. A prompt of 1 MB would stop the router for seconds.
        return self._plain.encode_batch_fast([text], add_special_tokens=False)[0]

    def encode(self, messages, context):
        """Return the prompt. Raise if it leaves no room for a reply."""
        if messages[0][0] != "system":
            messages = [("system", DEFAULT_SYSTEM), *messages]
        newline = self._encode("\n").ids
        ids = []
        for role, text in messages:
            encoded = self._encode(f"{role}\n{text}")
            if len(ids) + len(encoded) >= context:  # Known before a huge list is made.
                raise ApiError(400, f"The prompt does not fit in the context of {context} tokens",
                               "messages", "context_length_exceeded")
            ids += [self._start, *encoded.ids, self._end, *newline]
        return [*ids, self._start, *self._encode("assistant\n").ids]


# --- The thread that owns the router ------------------------------------------------------------

class Job:
    """One chat between its HTTP thread and the router's thread."""

    def __init__(self, prompt_ids, limit, user, stop_ids):
        self.prompt_ids, self.limit, self.user = prompt_ids, limit, user
        self.stop_ids = stop_ids  # none if the reply must go on until its limit
        self.chat = None  # only for the router's thread
        self.events = queue.SimpleQueue()  # lists of tokens, then None or the ApiError that ended it


class RouterThread(threading.Thread):
    """Makes all calls to the router. The other methods may be called from any thread."""

    def __init__(self, router, max_open):
        super().__init__(name="router", daemon=True)
        self._router, self._max_open = router, max_open
        self._orders = queue.SimpleQueue()  # (what to do, job)
        self._wake, self._waker = os.pipe()
        os.set_blocking(self._wake, False)
        os.set_blocking(self._waker, False)
        self._lock = threading.Lock()
        self._open = set()        # every job that is not over, also those the router has not seen yet
        self._stopping = self._over = False
        self.active_pid = None

    @property
    def open_chats(self):
        return len(self._open)

    @property
    def broken(self):
        return self._over and not self._stopping

    def submit(self, job):
        with self._lock:
            if self._over:
                raise ApiError(500, "The server has stopped")
            if len(self._open) >= self._max_open:
                raise ApiError(429, f"There are already {self._max_open} unfinished chats. Try again later.")
            self._open.add(job)
            self._order(self._start_chat, job)

    def cancel(self, job):
        """Nobody reads this chat any more. Does nothing if it is over."""
        with self._lock:
            if job in self._open:
                self._order(self._close_chat, job)

    def stop(self):
        """End every chat and close the router."""
        with self._lock:
            self._stopping = True
            if not self._over:
                self._order(None, None)
        self.join()

    def _order(self, action, job):
        """The lock is held, so the pipe cannot have been closed in the meantime."""
        self._orders.put((action, job))
        try:
            os.write(self._waker, b"x")
        except BlockingIOError:
            pass  # It is full of calls to wake up already.

    def run(self):
        reason = "The server is shutting down"
        try:
            while not self._stopping:
                self._router.poll(1, [self._wake])
                self._take_orders()
                for job in [job for job in self._open.copy() if job.chat is not None]:
                    self._deliver(job)
                self.active_pid = self._router.active_pid
        except Exception:
            traceback.print_exc()
            reason = "The server has failed"
        finally:
            self.active_pid = None
            try:
                self._router.close()
            finally:
                with self._lock:
                    self._over = True
                    jobs = list(self._open)
                    self._open.clear()
                    os.close(self._wake)
                    os.close(self._waker)
                for job in jobs:
                    job.events.put(ApiError(500, reason))

    def _take_orders(self):
        try:
            os.read(self._wake, 1 << 16)
        except BlockingIOError:
            return
        while not self._stopping:
            try:
                action, job = self._orders.get_nowait()
            except queue.Empty:
                return
            if job is not None:
                action(job)

    def _start_chat(self, job):
        # The router knows one stop token. _deliver looks for the others.
        try:
            job.chat = self._router.submit(job.prompt_ids, job.limit, next(iter(job.stop_ids), None), user=job.user)
        except ReplyFailed as error:
            self._finish(job, ApiError(500, str(error)))

    def _close_chat(self, job):
        if job in self._open:
            job.chat.close()
            self._finish(job)

    def _deliver(self, job):
        """Pass on what is new. Never waits for the client."""
        tokens, over, error = job.chat.take(), job.chat.done, job.chat.error
        for number, token in enumerate(tokens):
            if token in job.stop_ids:
                tokens, over, error = tokens[:number + 1], True, None
                job.chat.close()
                break
        if tokens:
            job.events.put(tokens)
        if over:
            self._finish(job, error and ApiError(500, str(error)))

    def _finish(self, job, error=None):
        with self._lock:
            self._open.discard(job)  # First, so that a client that has its whole reply is not counted any more.
        job.events.put(error)


# --- HTTP ---------------------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    """One connection. `self.server` is an HttpServer, and `self.server.api` the Server."""

    protocol_version = "HTTP/1.1"
    server_version, sys_version = "secondwind", ""
    timeout = READ_TIMEOUT
    disable_nagle_algorithm = True
    unread_body = False

    def __getattr__(self, name):
        if name.startswith("do_"):  # Every method comes here, so that a wrong one gets a proper answer.
            return self.answer
        raise AttributeError(name)

    def log_message(self, *_):
        pass

    def handle_expect_100(self):
        return True  # The client may send its body once the headers are found to be good: see read_body.

    def send_error(self, code, message=None, explain=None):
        """Called by the base class for requests that it cannot read."""
        self.close_connection = True
        self.send_json(code, ApiError(code, message or self.responses.get(code, ("Bad request",))[0]).body)

    def answer(self):
        self.started = False  # whether a part of the answer has been sent
        self.unread_body = "Transfer-Encoding" in self.headers or self.headers.get("Content-Length", "0") != "0"
        self.connection.settimeout(SEND_TIMEOUT)
        try:
            self.route()
        except ApiError as error:
            self.send_json(error.status, error.body)
        except OSError:
            self.close_connection = True  # The client has left, or does not read or write.
        except Exception:
            traceback.print_exc()
            self.close_connection = True
            if not self.started:
                self.send_json(500, ApiError(500, "Internal error").body)
        if self.unread_body:
            self.linger()
        self.connection.settimeout(READ_TIMEOUT)

    def route(self):
        # A web page that points its own domain at 127.0.0.1 still sends that domain here.
        hosts = self.headers.get_all("Host", [])
        if len(hosts) != 1 or not re.fullmatch(r"(127\.0\.0\.1|localhost)(:[0-9]*)?", hosts[0].strip(), re.I):
            raise ApiError(403, "The Host header must be 127.0.0.1 or localhost")
        path, api = self.path.split("?")[0], self.server.api
        if path not in ROUTES:
            raise ApiError(404, "There is nothing at this path")
        if self.command != ROUTES[path]:
            error = ApiError(405, f"Use {ROUTES[path]} for this path")
            self.send_json(405, error.body, Allow=ROUTES[path])
        elif path == "/health":
            if api.chats.broken:
                raise ApiError(500, "The server has failed")
            self.send_json(200, {"status": "ok", "active_pid": api.chats.active_pid, "chats": api.chats.open_chats})
        elif path == "/v1/models":
            self.send_json(200, {"object": "list", "data": [
                {"id": api.model, "object": "model", "created": api.created, "owned_by": "secondwind"}]})
        else:
            self.complete(parse_json(self.read_body()))

    def read_body(self):
        if self.headers.get_content_type() != "application/json":
            raise ApiError(415, "The Content-Type must be application/json")
        lengths = self.headers.get_all("Content-Length", [])
        if "Transfer-Encoding" in self.headers or len(lengths) != 1 or not re.fullmatch("[0-9]+", lengths[0].strip()):
            raise ApiError(400, "The request needs one valid Content-Length")
        digits = lengths[0].strip().lstrip("0") or "0"
        if len(digits) > 9 or int(digits) > MAX_BODY:
            raise ApiError(413, f"The body may have at most {MAX_BODY} bytes")
        if self.headers.get("Expect", "").lower() == "100-continue":
            self.send_response_only(100)
            self.end_headers()
        self.connection.settimeout(READ_TIMEOUT)
        body = self.rfile.read(int(digits))
        self.connection.settimeout(SEND_TIMEOUT)
        self.unread_body = False
        if len(body) < int(digits):
            self.close_connection = True
            raise ApiError(400, "The body is shorter than its Content-Length")
        return body

    def complete(self, request):
        api = self.server.api
        check_fields(request, api.model)
        prompt_ids = api.format.encode(parse_messages(request.get("messages")), api.context)
        room = api.context - len(prompt_ids)
        limit = request.get("max_completion_tokens", request.get("max_tokens", min(DEFAULT_TOKENS, max(room, 1))))
        if limit > room:
            raise ApiError(400, f"The prompt has {len(prompt_ids)} tokens and the reply may have {limit}, but both"
                                f" together must fit in {api.context}", "messages", "context_length_exceeded")
        job = Job(prompt_ids, limit, request.get("user"), () if request.get("ignore_eos") else api.stop_ids)
        api.chats.submit(job)
        try:
            if request.get("stream"):
                self.stream(job, request.get("stream_options", {}).get("include_usage") or False)
            else:
                self.reply(job)
        finally:
            api.chats.cancel(job)

    def pieces(self, job):
        """Yield (text, None) for what is new, and at last (text, finish_reason). Raise if the client leaves."""
        api, reason, job.count = self.server.api, "length", 0
        decoder = IncrementalDecoder(api.tokenizer)
        # Nothing is written while a chat waits, so only the socket itself tells that the client has gone.
        socket = select.poll()
        socket.register(self.connection, select.POLLRDHUP)
        while True:
            if job.events.empty() and socket.poll(0):
                raise ClientLeft
            try:
                event = job.events.get(timeout=LOOK_EVERY)
            except queue.Empty:
                continue
            if event is None:
                yield decoder.finish(), reason
                return
            if isinstance(event, ApiError):
                raise event
            job.count += len(event)
            if event[-1] in job.stop_ids:
                reason = "stop"
                event = event[:-1]
            yield "".join(decoder.push(token) for token in event), None

    def head(self, kind):
        return {"id": f"chatcmpl-{uuid.uuid4().hex}", "object": kind, "created": int(time.time()),
                "model": self.server.api.model}

    def usage(self, job):
        return {"prompt_tokens": len(job.prompt_ids), "completion_tokens": job.count,
                "total_tokens": len(job.prompt_ids) + job.count}

    def reply(self, job):
        head, texts = self.head("chat.completion"), []
        for text, reason in self.pieces(job):
            texts.append(text)
        message = {"role": "assistant", "content": "".join(texts)}
        self.send_json(200, {**head, "usage": self.usage(job), "choices": [
            {"index": 0, "message": message, "logprobs": None, "finish_reason": reason}]})

    def stream(self, job, include_usage):
        head = self.head("chat.completion.chunk")

        def event(data):
            return b"data: " + json.dumps(data).encode() + b"\n\n"

        def chunk(delta, reason=None):
            return event({**head, **({"usage": None} if include_usage else {}), "choices": [
                {"index": 0, "delta": delta, "logprobs": None, "finish_reason": reason}]})

        try:
            for text, reason in self.pieces(job):
                data = b""
                if not self.started:  # Only now, so that a chat that fails at once gets a real error status.
                    self.started = self.close_connection = True  # The end of the stream is the end of the connection.
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    data = chunk({"role": "assistant", "content": ""})
                if text:
                    data += chunk({"content": text})
                if reason is not None:
                    data += chunk({}, reason)
                    if include_usage:
                        data += event({**head, "choices": [], "usage": self.usage(job)})
                    data += b"data: [DONE]\n\n"
                if data:
                    self.wfile.write(data)
        except ApiError as error:
            if not self.started:
                raise
            self.wfile.write(event(error.body))

    def send_json(self, status, body, **headers):
        data = json.dumps(body).encode()
        if self.unread_body:  # Or the rest of this request would be taken for the next one.
            self.close_connection = True
        self.started = True
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for name, value in headers.items():
            self.send_header(name, value)
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def linger(self):
        """Throw away what the client still sends. Closing at once would reset the connection, and the
        client might never see why its request was refused."""
        self.close_connection = True
        until = time.monotonic() + LINGER
        try:
            self.connection.shutdown(1)  # Our side is done.
            while (left := until - time.monotonic()) > 0:
                self.connection.settimeout(left)
                if not self.connection.recv(1 << 16):
                    break
        except OSError:
            pass


class HttpServer(ThreadingHTTPServer):
    request_queue_size = 128

    def __init__(self, port, api):
        self.api = api
        self.clients = {}  # thread: its connection
        super().__init__((HOST, port), Handler)

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)  # HTTPServer would also ask the DNS for our name.
        self.server_name, self.server_port = self.server_address

    def process_request(self, request, client_address):
        thread = threading.Thread(target=self.process_request_thread, args=(request, client_address), daemon=True)
        self.clients[thread] = request
        thread.start()

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            del self.clients[threading.current_thread()]

    def handle_error(self, request, client_address):
        if not isinstance(sys.exception(), OSError):  # Clients may leave at any time.
            traceback.print_exc()

    def hang_up(self, how, patience):
        """Shut every connection down and wait for the threads."""
        clients = list(self.clients.copy().items())
        for _, connection in clients:
            try:
                connection.shutdown(how)
            except OSError:
                pass  # Closed already.
        until = time.monotonic() + patience
        for thread, _ in clients:
            thread.join(max(0, until - time.monotonic()))


class Server:
    """Serves `router` on 127.0.0.1 inside a `with` block, which closes the router at its end.

    `stop_ids`: each of these tokens ends a reply and is not shown. The most common one should be first.
    More than `max_open` unfinished chats are refused. `port=0` takes a free port.
    """

    def __init__(self, router, tokenizer, *, model, context, stop_ids, port=0, max_open=64):
        self.tokenizer, self.model, self.context = tokenizer, model, context
        self.stop_ids, self.created = tuple(stop_ids), int(time.time())
        self.format = ChatFormat(tokenizer)
        self.chats = RouterThread(router, max_open)
        self._port, self._http = port, None

    @property
    def url(self):
        return f"http://{HOST}:{self._http.server_port}"

    @property
    def active_pid(self):
        """The worker that is writing, or would write the next chat. None while there is none."""
        return self.chats.active_pid

    def __enter__(self):
        self._http = HttpServer(self._port, self)
        self.chats.start()
        threading.Thread(target=self._http.serve_forever, name="http", daemon=True).start()
        return self

    def __exit__(self, *_):
        self._http.shutdown()
        self.chats.stop()  # Every open chat gets an error, which its thread can still send.
        self._http.hang_up(0, 1)  # No more requests. That ends the threads that wait for one.
        self._http.hang_up(2, 2)  # And those of clients that do not read.
        self._http.server_close()


def main():
    parser = argparse.ArgumentParser(prog="python -m secondwind.server", description="Serve Qwen2.5-0.5B over HTTP.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-backup", action="store_true", help="recover by rereading the chats")
    args = parser.parse_args()

    def stop(*_):
        for number in (signal.SIGINT, signal.SIGTERM):
            signal.signal(number, signal.SIG_IGN)  # We are stopping already.
        raise SystemExit

    def notify(message):
        if any(news in message for news in ("died", "killing it", "takes over")):
            print(message, flush=True)

    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, stop)
    tokenizer = Tokenizer.from_file(str(model_dir() / "tokenizer.json"))
    print("loading two workers...", flush=True)
    with Router(partial(load_model, shared_weights_dir()), notify=notify, backup=not args.no_backup) as router:
        router.wait_ready()
        with Server(router, tokenizer, model=MODEL, context=CONTEXT, stop_ids=STOP_IDS, port=args.port) as server:
            print(f"serving {MODEL} at {server.url}", flush=True)
            shown = None
            while True:
                active = server.active_pid
                if active not in (None, shown):
                    print(f"worker {active} is the active one. Kill it: kill -9 {active}", flush=True)
                    shown = active
                time.sleep(0.1)


if __name__ == "__main__":
    main()
