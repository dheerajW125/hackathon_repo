
import logging
from pathlib import Path
from nemoguardrails import LLMRails, RailsConfig
from pipecat.processors.frame_processor import FrameProcessor, FrameDirection
from pipecat.frames.frames import LLMContextFrame, TextFrame, LLMFullResponseStartFrame, LLMFullResponseEndFrame
from pipecat.processors.frame_processor import FrameProcessor

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent   
GUARDRAILS_PATH = BASE_DIR / "nemo_guardrails"


class GuardrailsService:
    def __init__(self):
        # print("Guardrails path:", GUARDRAILS_PATH)  # debug once
        config = RailsConfig.from_path(str(GUARDRAILS_PATH))
        self.rails = LLMRails(config)

    async def process_input(self, messages):
        return await self.rails.generate_async(messages=messages)

    async def process_output(self, messages):
        return await self.rails.generate_async(messages=messages)

from pipecat.processors.frame_processor import FrameProcessor


class GuardrailsProcessor(FrameProcessor):
    def __init__(self, guardrails):
        super().__init__()
        self.guardrails = guardrails

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMContextFrame):
            messages = frame.context.messages
            user_msgs = [m for m in messages if m["role"] == "user"]

            if user_msgs:
                try:
                    result = await self.guardrails.rails.generate_async(
                        messages=[{"role": "user", "content": user_msgs[-1]["content"]}]
                    )
                    blocked_content = result.get("content", "")
                    # If guardrails returned a canned block response, emit it and skip LLM
                    if blocked_content:
                        await self.push_frame(TextFrame(blocked_content), direction)
                        await self.push_frame(LLMFullResponseEndFrame(), direction)
                        return
                except Exception as e:
                    logger.warning(f"Guardrails input check failed: {e}")

        await self.push_frame(frame, direction)


class GuardrailsOutputProcessor(FrameProcessor):
    def __init__(self, guardrails):
        super().__init__()
        self.guardrails = guardrails

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)





# class GuardrailsOutputProcessor(FrameProcessor):
#     def __init__(self, guardrails):
#         super().__init__()
#         self.guardrails = guardrails

#     async def process(self, frame):
#         if hasattr(frame, "messages"):

#             result = await self.guardrails.rails.generate_async(
#                 messages=frame.messages
#             )

#             frame.messages = result.get("messages", frame.messages)

#         await self.push(frame)