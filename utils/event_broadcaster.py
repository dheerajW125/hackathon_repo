import asyncio
import time

from pipecat.frames.frames import (
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesUpdateFrame,
    TextFrame,
    TranscriptionFrame,
)
from pipecat.processors.frame_processor import FrameProcessor


class TextEventBroadcaster(FrameProcessor):
    """
    Sits in the pipeline between llm and tts.
    - Captures TranscriptionFrame (user speech passing through from stt)
    - Falls back to LLMMessagesUpdateFrame if TranscriptionFrame is swallowed upstream
    - Accumulates TextFrame tokens between LLMFullResponseStartFrame/EndFrame
    Pushes JSON events to an asyncio.Queue shared with the /ws/events endpoint.
    """

    def __init__(self, queue: asyncio.Queue):
        super().__init__()
        self._queue = queue
        self._llm_buffer: list[str] = []
        self._seen_user: set[str] = set()

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)

        if isinstance(frame, TranscriptionFrame):
            self._seen_user.add(frame.text)
            await self._queue.put({
                "type": "transcript",
                "role": "user",
                "text": frame.text,
                "timestamp": time.time(),
            })

        elif isinstance(frame, LLMMessagesUpdateFrame):
            # Fallback: fires when speculative speech skips TranscriptionFrame
            for msg in reversed(frame.messages):
                if msg["role"] == "user":
                    text = msg.get("content", "")
                    if text and text not in self._seen_user:
                        self._seen_user.add(text)
                        await self._queue.put({
                            "type": "transcript",
                            "role": "user",
                            "text": text,
                            "timestamp": time.time(),
                        })
                    break

        elif isinstance(frame, LLMFullResponseStartFrame):
            self._llm_buffer = []

        elif isinstance(frame, TextFrame):
            self._llm_buffer.append(frame.text)

        elif isinstance(frame, LLMFullResponseEndFrame):
            if self._llm_buffer:
                await self._queue.put({
                    "type": "transcript",
                    "role": "assistant",
                    "text": "".join(self._llm_buffer),
                    "timestamp": time.time(),
                })
                self._llm_buffer = []

        await self.push_frame(frame, direction)
