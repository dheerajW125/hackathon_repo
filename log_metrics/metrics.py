import json
import time

from pipecat.frames.frames import MetricsFrame
from pipecat.metrics.metrics import (
    LLMUsageMetricsData,
    ProcessingMetricsData,
    TTFBMetricsData,
    TTSUsageMetricsData,
)
from pipecat.processors.frame_processor import FrameProcessor
from nvidia_pipecat.services.riva_speech import NemotronASRService


GLOBAL_METRICS = []
METRICS_FILE = "/home/ubuntu/debt-collections-v1/log_metrics/metrics.json"


class MetricsCollector(FrameProcessor):

    def __init__(self, event_queue):
        super().__init__()
        self.event_queue = event_queue

    def map_category(self, processor):
        if not processor:
            return "unknown"

        processor = processor.upper()

        if "ASR" in processor:
            return "asr"

        elif "LLM" in processor:
            return "llm"

        elif "TTS" in processor:
            return "tts"

        return "other"

    async def emit_metric(
        self,
        category,
        metric_type,
        value,
        timestamp=None,
        processor=None
    ):

        payload = {
            "type": "metrics",
            "category": category,
            "metric_type": metric_type,
            "value": value,
            "timestamp": timestamp or time.time(),
        }

        if processor:
            payload["processor"] = processor

        if self.event_queue:
            await self.event_queue.put(payload)

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)

        if isinstance(frame, MetricsFrame):

            for d in frame.data:

                timestamp = time.time()

                record = {
                    "timestamp": timestamp,
                    "processor": getattr(d, "processor", None),
                    "type": d.__class__.__name__,
                    "value": None,
                }

                #
                # TTFB METRICS
                #
                if isinstance(d, TTFBMetricsData):

                    record["value"] = d.value

                    GLOBAL_METRICS.append(record)

                    await self.emit_metric(
                        category=self.map_category(record["processor"]),
                        metric_type="TTFB",
                        value=d.value,
                        timestamp=timestamp,
                        processor=record["processor"]
                    )

                #
                # PROCESSING LATENCY
                #
                elif isinstance(d, ProcessingMetricsData):

                    record["value"] = d.value

                    GLOBAL_METRICS.append(record)

                    await self.emit_metric(
                        category=self.map_category(record["processor"]),
                        metric_type="ProcessingLatency",
                        value=d.value,
                        timestamp=timestamp,
                        processor=record["processor"]
                    )

                #
                # LLM TOKEN USAGE
                #
                elif isinstance(d, LLMUsageMetricsData):

                    tokens = d.value

                    token_payload = {
                        "prompt_tokens": tokens.prompt_tokens,
                        "completion_tokens": tokens.completion_tokens,
                        "total_tokens": tokens.total_tokens,
                    }

                    record["value"] = token_payload

                    GLOBAL_METRICS.append(record)

                    print(
                        f"🔥 LLM TOKENS | "
                        f"Prompt={tokens.prompt_tokens} | "
                        f"Completion={tokens.completion_tokens} | "
                        f"Total={tokens.total_tokens}"
                    )

                    #
                    # SEND TOKEN METRICS
                    #
                    await self.emit_metric(
                        category="llm",
                        metric_type="LLMTokenUsage",
                        value=token_payload,
                        timestamp=timestamp,
                        processor=record["processor"]
                    )

                    #
                    # OPTIONAL COST ESTIMATION
                    #
                    estimated_cost = round(
                        (
                            tokens.prompt_tokens * 0.0000015
                        ) +
                        (
                            tokens.completion_tokens * 0.000002
                        ),
                        6
                    )

                    await self.emit_metric(
                        category="llm",
                        metric_type="LLMCostEstimate",
                        value=estimated_cost,
                        timestamp=timestamp,
                        processor=record["processor"]
                    )

                #
                # TTS USAGE
                #
                elif isinstance(d, TTSUsageMetricsData):

                    record["value"] = d.value

                    GLOBAL_METRICS.append(record)

                    await self.emit_metric(
                        category="tts",
                        metric_type="TTSUsage",
                        value=d.value,
                        timestamp=timestamp,
                        processor=record["processor"]
                    )

                else:
                    continue

        await self.push_frame(frame, direction)


def get_metrics():
    return GLOBAL_METRICS


#
# CUSTOM ASR SERVICE WITH LIVE LATENCY METRICS
#
class NemotronASRServiceWithMetrics(NemotronASRService):

    def __init__(self, *args, event_queue=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.event_queue = event_queue

    async def emit_metric(
        self,
        category,
        metric_type,
        value,
        timestamp=None
    ):

        if self.event_queue:
            await self.event_queue.put({
                "type": "metrics",
                "category": category,
                "metric_type": metric_type,
                "value": value,
                "timestamp": timestamp or time.time(),
            })

    async def _handle_response(self, response):

        for result in response.results:

            if result and not result.alternatives:
                continue

            transcript = result.alternatives[0].transcript

            if (
                transcript
                and result.is_final
                and result.audio_processed
            ):

                compute_latency = (
                    self._audio_duration_counter
                    - result.audio_processed
                )

                timestamp = time.time()

                metric = {
                    "type": "ASRLatency",
                    "value": compute_latency,
                    "timestamp": timestamp,
                    "processor": self.name
                }

                GLOBAL_METRICS.append(metric)

                print(
                    f"🔥 ASR LATENCY (LIVE): "
                    f"{compute_latency:.3f}s"
                )

                #
                # SEND LIVE ASR LATENCY
                #
                await self.emit_metric(
                    category="asr",
                    metric_type="ASRLatency",
                    value=compute_latency,
                    timestamp=timestamp
                )

                #
                # SEND LIVE TRANSCRIPT
                #
                if self.event_queue:

                    await self.event_queue.put({
                        "type": "transcript",
                        "role": "user",
                        "text": transcript,
                        "timestamp": timestamp
                    })

        await super()._handle_response(response)

















# import json
# import time

# from pipecat.frames.frames import MetricsFrame
# from pipecat.metrics.metrics import (
#     LLMUsageMetricsData,
#     ProcessingMetricsData,
#     # TextAggregationMetricsData,
#     TTFBMetricsData,
#     TTSUsageMetricsData,
# )
# from pipecat.processors.frame_processor import FrameProcessor

# GLOBAL_METRICS = []
# METRICS_FILE = "/home/ubuntu/debt-collections-v1/log_metrics/metrics.json"


# class MetricsCollector(FrameProcessor):

#     def __init__(self, event_queue):
#         super().__init__()
#         self.event_queue = event_queue

#     def map_category(self, processor):
#         if not processor:
#             return "unknown"
#         if "ASR" in processor:
#             return "asr"
#         elif "LLM" in processor:
#             return "llm"
#         elif "TTS" in processor:
#             return "tts"
#         return "other"

#     async def process_frame(self, frame, direction):
#         await super().process_frame(frame, direction)

#         if isinstance(frame, MetricsFrame):

#             for d in frame.data:
#                 record = {
#                     "timestamp": time.time(),
#                     "processor": getattr(d, "processor", None),
#                     "type": d.__class__.__name__,
#                     "value": None,
#                 }

#                 if isinstance(d, TTFBMetricsData):
#                     record["value"] = d.value

#                 elif isinstance(d, ProcessingMetricsData):
#                     record["value"] = d.value

#                 elif isinstance(d, LLMUsageMetricsData):
#                     tokens = d.value
#                     record["value"] = {
#                         "prompt_tokens": tokens.prompt_tokens,
#                         "completion_tokens": tokens.completion_tokens,
#                         "total_tokens": tokens.total_tokens,
#                     }
#                     GLOBAL_METRICS.append(record)
#                 elif isinstance(d, TTSUsageMetricsData):
#                     record["value"] = d.value

#                 else:
#                     continue

#                 GLOBAL_METRICS.append(record)

#                 # 🔥 send to frontend
#                 await self.event_queue.put({
#                     "type": "metrics",
#                     "category": self.map_category(record["processor"]),
#                     "metric_type": record["type"],
#                     "value": record["value"],
#                     "timestamp": record["timestamp"]
#                 })

#         await self.push_frame(frame, direction)

# def get_metrics():
#     return GLOBAL_METRICS


# import time
# from nvidia_pipecat.services.riva_speech import NemotronASRService
# # from log_metrics.metrics import GLOBAL_METRICS


# class NemotronASRServiceWithMetrics(NemotronASRService):

#     def __init__(self, *args, event_queue=None, **kwargs):
#         super().__init__(*args, **kwargs)
#         self.event_queue = event_queue

#     async def _handle_response(self, response):

#         for result in response.results:
#             if result and not result.alternatives:
#                 continue

#             transcript = result.alternatives[0].transcript

#             if transcript and result.is_final and result.audio_processed:

#                 compute_latency = self._audio_duration_counter - result.audio_processed

#                 metric = {
#                     "type": "ASRLatency",
#                     "value": compute_latency,
#                     "timestamp": time.time(),
#                     "processor": self.name
#                 }

#                 GLOBAL_METRICS.append(metric)

#                 print(f"🔥 ASR LATENCY (LIVE): {compute_latency:.3f}s")

#                 # 🔥 send to frontend
#                 if self.event_queue:
#                     await self.event_queue.put({
#                         "type": "metrics",
#                         "category": "asr",
#                         "metric_type": "ASRLatency",
#                         "value": compute_latency,
#                         "timestamp": time.time()
#                     })
#                     await self.event_queue.put({
#                         "type": "transcript",
#                         "role": "user",
#                         "text": transcript,
#                         "timestamp": time.time()
#                     })

#         await super()._handle_response(response)