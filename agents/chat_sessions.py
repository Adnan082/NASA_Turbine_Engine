"""Chat history, held per visitor and bounded in length, idle time and number."""
import secrets
import threading
import time

MAX_MESSAGES = 20            # ten question-and-answer pairs
IDLE_SECONDS = 30 * 60
MAX_SESSIONS = 1000


class ChatSession:
    def __init__(self, max_messages=MAX_MESSAGES, idle_seconds=IDLE_SECONDS, clock=time.monotonic):
        self.lock = threading.Lock()  # one question at a time per session
        self._messages = []
        self._max_messages = max_messages
        self._idle_seconds = idle_seconds
        self._clock = clock
        self._last_used = clock()

    def expired(self):
        return self._clock() - self._last_used > self._idle_seconds

    def touch(self):
        self._last_used = self._clock()

    def history(self):
        if self.expired():
            self.clear()
        self.touch()
        return list(self._messages)

    def add_exchange(self, question, answer):
        """Add both sides together, so a failed AI call leaves no unanswered message."""
        self._messages += [{"role": "user", "content": question},
                           {"role": "assistant", "content": answer}]
        self._messages = self._messages[-self._max_messages:]
        self.touch()

    def clear(self):
        self._messages = []


class SessionStore:
    """Sessions for the API. Only the server creates IDs."""

    def __init__(self, max_sessions=MAX_SESSIONS, **session_options):
        self._sessions = {}
        self._lock = threading.Lock()
        self._max_sessions = max_sessions
        self._options = session_options

    def get_or_create(self, session_id=None):
        """Return (id, session). An unknown or expired ID gets a new one, never adopted."""
        with self._lock:
            self._sessions = {k: s for k, s in self._sessions.items() if not s.expired()}
            session = self._sessions.pop(session_id, None)
            if session is None:
                session_id, session = secrets.token_urlsafe(24), ChatSession(**self._options)
            while len(self._sessions) >= self._max_sessions:
                self._sessions.pop(next(iter(self._sessions)))  # least recently used
            session.touch()
            self._sessions[session_id] = session
            return session_id, session
