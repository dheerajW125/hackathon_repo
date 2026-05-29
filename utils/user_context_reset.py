"""
user_context_reset.py

WHY THIS EXISTS:
NvidiaUserContextAggregator appends every new final transcript to the
current user message until the LLM produces a reply. When the LLM is
interrupted (user speaks again before the agent responds), the next
transcript gets concatenated:

  Turn 1: user = "hello"
  Turn 2: user = "hello  can you hear me"    ← appended, not replaced
  Turn 3: user = "hello  can you hear me  hello"  ← keeps growing

This growing user message inflates the prompt on every call, which is
why TTFB compounds: 3s → 4s → 13s.

This processor sits BEFORE context_aggregator.user() in the pipeline.
It intercepts TranscriptionFrame (final ASR output) and rewrites the
last user message in the LLMContext to ONLY the current utterance,
discarding any previously accumulated fragments from interrupted turns.
"""

from pipecat.frames.frames import Frame, TranscriptionFrame, TextFrame
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.pipeline.pipeline import FrameDirection
from pipecat.processors.aggregators.llm_context import LLMContext
from loguru import logger


class UserMessageResetProcessor(FrameProcessor):
    """
    Replaces the last pending user message in LLMContext with the
    latest final transcript instead of appending to it.

    Place this BEFORE context_aggregator.user() in the pipeline:

        pipeline = Pipeline([
            transport.input(),
            stt,
            UserMessageResetProcessor(context),   # <-- here
            context_aggregator.user(),
            llm,
            ...
        ])
    """

    def __init__(self, context: LLMContext):
        super().__init__()
        self._context = context

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, TranscriptionFrame) and frame.text.strip():
            self._drop_pending_user_fragments()
            logger.debug(
                f"UserMessageResetProcessor: reset user message to '{frame.text.strip()}'"
            )

        await self.push_frame(frame, direction)

    def _drop_pending_user_fragments(self):
        """
        Remove any trailing user messages that have not yet received
        an assistant reply. These are the accumulated interrupted fragments.
        """
        messages = self._context.messages
        # Walk backwards and remove consecutive user-role entries at the tail
        # that have no assistant message after them.
        while messages and messages[-1].get("role") == "user":
            messages.pop()
