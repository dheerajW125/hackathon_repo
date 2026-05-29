# utils/sessions.py

import asyncio
from dataclasses import dataclass, field
import time
from typing import Dict, Any


@dataclass
class Session:
    stream_id: str
    context: Any
    rag_processor: Any
    messages: list = field(default_factory=list)
    pipeline: Any = None
    event_queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    created_at: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)
    call_sid: str = ""


class SessionManager:
    def __init__(self):
        self.sessions: Dict[str, Session] = {}

    def get(self, stream_id):
        return self.sessions.get(stream_id)

    def create(self, stream_id, context, rag_processor, messages):
        session = Session(
            stream_id=stream_id,
            context=context,
            rag_processor=rag_processor,
            messages=messages,
        )
        self.sessions[stream_id] = session
        return session

    def delete(self, stream_id):
        if stream_id in self.sessions:
            del self.sessions[stream_id]

    def cleanup(self, ttl=1800):
        now = time.time()
        expired = [
            sid for sid, s in self.sessions.items()
            if now - s.last_active > ttl
        ]
        for sid in expired:
            del self.sessions[sid]


# global instance
session_manager = SessionManager()