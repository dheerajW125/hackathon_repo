"""
SemanticTurnDetector — accumulates transcript frames and flushes when turn is complete.
Handles race condition where TranscriptionFrame arrives after UserStoppedSpeakingFrame.
Also handles mid-sentence pauses sending multiple TranscriptionFrames.
"""

import asyncio
import os
import dataclasses
import re
from pipecat.frames.frames import (
    Frame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.pipeline.pipeline import FrameDirection
from loguru import logger

SEMANTIC_TIMEOUT   = float(os.getenv("SEMANTIC_TIMEOUT",   "3.5"))
SEMANTIC_MIN_WORDS = int(os.getenv("SEMANTIC_MIN_WORDS",   "6"))
ACCUMULATION_SECS  = float(os.getenv("ACCUMULATION_SECS",  "0.8"))

_INCOMPLETE_PATTERNS = re.compile(
    r"^(it is|my name is|i am|i'm|the|and|but|so|of|um+|uh+|hmm+|yeah|okay|right|"
    r"yes this is|this is|i cannot|i can|i will|i have|i was|i've|"
    r"currently|facing|because|since|when|while|although|"
    r"\d{1,3}|[a-z] [a-z]|[a-z]{1,2})\.?$",
    re.IGNORECASE
)

_COMPLETE_PATTERNS = re.compile(
    r"^(yes|no|sure|fine|okay|ok|correct|that'?s right|absolutely)\.?$",
    re.IGNORECASE
)


class SemanticTurnDetector(FrameProcessor):
    def __init__(self):
        super().__init__()
        self._turn_chunks: list[str] = []
        self._user_speaking = False
        self._user_stopped = False
        self._timeout_task: asyncio.Task | None = None
        self._last_frame: TranscriptionFrame | None = None

    def _cancel_timeout(self):
        if self._timeout_task and not self._timeout_task.done():
            self._timeout_task.cancel()
            self._timeout_task = None

    def _accumulated_text(self) -> str:
        return " ".join(self._turn_chunks).strip()

    async def _flush(self, reason: str):
        text = self._accumulated_text()
        if text and self._last_frame:
            logger.debug(f"SemanticTurnDetector: flushing ({reason}): '{text}'")
            merged = dataclasses.replace(self._last_frame, text=text)
            await self.push_frame(merged, FrameDirection.DOWNSTREAM)
        self._turn_chunks.clear()
        self._last_frame = None
        self._user_stopped = False

    async def _timeout_flush(self):
        try:
            await asyncio.sleep(SEMANTIC_TIMEOUT)
            await self._flush("timeout")
        except asyncio.CancelledError:
            pass

    async def _accumulation_flush(self):
        """Wait for accumulation window — resets on every new chunk."""
        try:
            await asyncio.sleep(ACCUMULATION_SECS)
            await self._evaluate_and_flush()
        except asyncio.CancelledError:
            pass

    def _rule_based_check(self, text: str) -> bool | None:
        stripped = text.strip()
        words = stripped.split()

        if len(words) < SEMANTIC_MIN_WORDS:
            if _COMPLETE_PATTERNS.match(stripped):
                return True
            return False

        if _INCOMPLETE_PATTERNS.match(stripped):
            return False

        last_word = words[-1].lower().rstrip(".,!?")
        incomplete_endings = {
            "and", "but", "so", "because", "or", "the", "a", "an",
            "is", "are", "was", "were", "i", "my", "of", "it",
            "to", "for", "with", "in", "on", "at", "by", "from",
            "this", "that", "these", "those", "am", "be", "been",
            "have", "has", "had", "will", "would", "could", "should",
            "can", "may", "might", "shall", "do", "does", "did",
            "not", "no", "now", "just", "also", "then", "when",
            "currently", "facing", "some", "any", "all", "both"
        }
        if last_word in incomplete_endings:
            return False

        if len(words) < 5:
            return False

        return None

    async def _is_complete(self, text: str) -> bool:
        rule_result = self._rule_based_check(text)
        if rule_result is not None:
            logger.debug(f"SemanticTurnDetector: rule says {'COMPLETE' if rule_result else 'INCOMPLETE'} for: '{text}'")
            return rule_result

        words = text.strip().split()

        if len(words) >= 6:
            return True

        if text.strip()[-1] in ".?!":
            return True

        last_word = words[-1].lower().rstrip(".,")
        incomplete_endings = {"and", "but", "so", "because", "or",
                              "the", "a", "an", "is", "are", "i", "my"}
        if len(words) >= 4 and last_word not in incomplete_endings:
            return True

        return False

    async def _evaluate_and_flush(self):
        text = self._accumulated_text()
        if not text:
            return

        complete = await self._is_complete(text)
        if complete:
            self._cancel_timeout()
            await self._flush("semantic")
        else:
            logger.debug(f"SemanticTurnDetector: holding, waiting for more: '{text}'")
            self._cancel_timeout()
            self._timeout_task = asyncio.create_task(self._timeout_flush())

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, UserStartedSpeakingFrame):
            self._user_speaking = True
            self._user_stopped = False
            self._cancel_timeout()
            await self.push_frame(frame, direction)

        elif isinstance(frame, UserStoppedSpeakingFrame):
            self._user_speaking = False
            self._user_stopped = True
            await self.push_frame(frame, direction)

            if self._accumulated_text():
                # Wait for accumulation window before evaluating
                self._cancel_timeout()
                self._timeout_task = asyncio.create_task(self._accumulation_flush())
            else:
                logger.debug("SemanticTurnDetector: stop received but no transcript yet — waiting")
                self._cancel_timeout()
                self._timeout_task = asyncio.create_task(self._timeout_flush())

        elif isinstance(frame, TranscriptionFrame):
            self._turn_chunks.append(frame.text.strip())
            self._last_frame = frame
            logger.debug(f"SemanticTurnDetector: accumulated: '{self._accumulated_text()}'")

            # Always reset accumulation window on new chunk
            self._cancel_timeout()
            if self._user_stopped and not self._user_speaking:
                self._timeout_task = asyncio.create_task(self._accumulation_flush())

        else:
            await self.push_frame(frame, direction)
