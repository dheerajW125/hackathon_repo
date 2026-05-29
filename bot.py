"""Speech-to-speech conversation bot using NVIDIA NIM + ElevenLabs TTS.

Latency chain optimised:
  ASR   : ~0.13s  (Nemotron ASR — already fast)
  LLM   : ~0.9s   (NVIDIA NIM Llama 3.1 8B)
  TTS   : ~0.2s   (ElevenLabs turbo — vs ~0.5s for Nemotron TTS)
  ─────────────────────────────────────────────────────
  Total : ~1.2s   first audio byte (was ~1.6-2s)

Why ElevenLabs instead of Nemotron TTS:
  - ElevenLabs streams audio sentence-by-sentence with ~200ms TTFA
  - Nemotron TTS buffers the full synthesis before streaming (~400-500ms)
  - You already have ELVEN_LABS_API_KEY in .env — no new credentials

To switch back to Nemotron TTS: set USE_ELEVENLABS_TTS=false in .env
"""

import asyncio
import os
from enum import Enum
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    LLMMessagesUpdateFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TranscriptionFrame,
    Frame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.pipeline.pipeline import FrameDirection
from pipecat.serializers.protobuf import ProtobufFrameSerializer
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams, FastAPIWebsocketTransport

# ElevenLabs TTS — lower latency than Nemotron for first audio byte
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService

from nvidia_pipecat.processors.nvidia_context_aggregator import (
    NvidiaTTSResponseCacher,
    create_nvidia_context_aggregator,
)
from nvidia_pipecat.services.nvidia_llm import NvidiaLLMService
from nvidia_pipecat.services.riva_speech import NemotronTTSService
from nvidia_pipecat.utils.logging import setup_default_logging

from rag.rag_processor import RAGProcessor
from utils.sessions import session_manager
from utils.sys_prompt import prompt
from utils.sentiment import analyze as analyze_sentiment
from utils.event_broadcaster import TextEventBroadcaster
from utils.user_context_reset import UserMessageResetProcessor
from utils.semantic_turn_detector import SemanticTurnDetector

from nemo_guardrails.guardrails import GuardrailsService

load_dotenv(override=True)

import time
from log_metrics.metrics import MetricsCollector, get_metrics, NemotronASRServiceWithMetrics
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


# ---------------------------------------------------------------------------
# VAD profile
# ---------------------------------------------------------------------------
class VADProfile(Enum):
    SILERO = "Silero"
    ASR = "ASR"


VAD_PROFILE = VADProfile(os.getenv("VAD_PROFILE", VADProfile.ASR.value))

setup_default_logging(level="DEBUG", exclude_warning=True)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
NVIDIA_API_KEY   = os.getenv("NVIDIA_API_KEY")
NVIDIA_LLM_URL   = os.getenv("NVIDIA_LLM_URL",   "https://integrate.api.nvidia.com/v1")
NVIDIA_LLM_MODEL = os.getenv("NVIDIA_LLM_MODEL", "meta/llama-3.1-8b-instruct")
LLM_MAX_TOKENS   = int(os.getenv("LLM_MAX_TOKENS", "80"))

# TTS selection — ElevenLabs by default for lower latency
USE_ELEVENLABS_TTS = os.getenv("USE_ELEVENLABS_TTS", "true").lower() == "true"
ELEVENLABS_API_KEY = os.getenv("ELVEN_LABS_API_KEY")
ELEVENLABS_VOICE_ID = os.getenv("ELVEN_LABS_VOICE_ID", "XrExE9yKIg1WjnnlVkGX")


# ---------------------------------------------------------------------------
# PlaybackGuardProcessor
# ---------------------------------------------------------------------------
class PlaybackGuardProcessor(FrameProcessor):
    """
    Drops TranscriptionFrames while TTS audio is actively playing.
    Prevents the agent's own speaker output from triggering false interruptions.
    """

    def __init__(self):
        super().__init__()
        self._tts_playing = False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, TTSStartedFrame):
            self._tts_playing = True
            logger.debug("PlaybackGuardProcessor: TTS started — blocking ASR transcripts")
            await self.push_frame(frame, direction)

        elif isinstance(frame, TTSStoppedFrame):
            self._tts_playing = False
            logger.debug("PlaybackGuardProcessor: TTS stopped — ASR transcripts unblocked")
            await self.push_frame(frame, direction)

        elif isinstance(frame, TranscriptionFrame) and self._tts_playing:
            logger.debug(
                f"PlaybackGuardProcessor: dropped transcript during TTS playback: '{frame.text}'"
            )
            # Swallow — this is the agent's own voice picked up by the mic

        else:
            await self.push_frame(frame, direction)


# ---------------------------------------------------------------------------
# Bot runner
# ---------------------------------------------------------------------------
async def run_bot(websocket: WebSocket, stream_id: str):
    """Run the voice agent bot with WebSocket."""

    # ── Session management ──────────────────────────────────────────────────
    session = session_manager.get(stream_id)

    if not session:
        messages = [{"role": "system", "content": prompt}]
        context = LLMContext(messages)
        rag_processor = RAGProcessor()

        session = session_manager.create(
            stream_id=stream_id,
            context=context,
            rag_processor=rag_processor,
            messages=messages,
        )
    else:
        context = session.context
        rag_processor = session.rag_processor
        messages = session.messages

    metrics_collector = MetricsCollector(session.event_queue)

    # ── VAD ─────────────────────────────────────────────────────────────────
    vad_analyzer = SileroVADAnalyzer(
        params=VADParams(
            confidence=float(os.getenv("VAD_CONFIDENCE", "0.80")),
            start_secs=float(os.getenv("VAD_START_SECS", "0.3")),
            stop_secs=float(os.getenv("VAD_STOP_SECS", "0.8")),
        )
    )

    # ── WebSocket transport ─────────────────────────────────────────────────
    transport = FastAPIWebsocketTransport(
        websocket=websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_in_sample_rate=16000,
            audio_out_enabled=True,
            audio_out_sample_rate=22050,
            audio_out_10ms_chunks=8,   # 60ms packets — smoother at 22kHz
            add_wav_header=True,
            serializer=ProtobufFrameSerializer(),
            vad_analyzer=vad_analyzer,
        ),
    )

    # ── LLM provider selection ───────────────────────────────────────────────
    
    llm = NvidiaLLMService(
        api_key=NVIDIA_API_KEY or "local",
        base_url=NVIDIA_LLM_URL,
        model=NVIDIA_LLM_MODEL,
        params=NvidiaLLMService.InputParams(
            max_tokens=LLM_MAX_TOKENS,
            temperature=0.7,
            top_p=0.9,
            stop=[".", "?", "!"],
        ),
    )

    # ── STT: Nemotron ASR ───────────────────────────────────────────────────
    stt = NemotronASRServiceWithMetrics(
        server=os.getenv("ASR_SERVER_URL", "grpc.nvcf.nvidia.com:443"),
        api_key=NVIDIA_API_KEY,
        language=os.getenv("ASR_LANGUAGE", "en-US"),
        sample_rate=16000,
        model=os.getenv(
            "ASR_MODEL_NAME",
            "parakeet-1.1b-en-US-asr-streaming-silero-vad-sortformer",
        ),
        generate_interruptions=VAD_PROFILE == VADProfile.ASR,
        automatic_punctuation=True,
        stop_history=300,
        stop_history_eou=180,
        event_queue=session.event_queue,
    )

    # ── TTS: ElevenLabs (default) or Nemotron ───────────────────────────────
    if USE_ELEVENLABS_TTS:
        eleven_model  = os.getenv("ELEVEN_MODEL",        "eleven_turbo_v2_5")
        eleven_voice  = os.getenv("ELVEN_LABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")  # Rachel
        eleven_stab   = float(os.getenv("ELEVEN_STABILITY",   "0.75"))
        eleven_sim    = float(os.getenv("ELEVEN_SIMILARITY",  "0.90"))
        eleven_style  = float(os.getenv("ELEVEN_STYLE",       "0.20"))
        eleven_speed  = float(os.getenv("ELEVEN_SPEED",       "1.00"))
        eleven_format = os.getenv("ELEVEN_OUTPUT_FORMAT", "pcm_22050")
        logger.info(
            f"TTS: ElevenLabs model={eleven_model} voice={eleven_voice} "
            f"format={eleven_format} stability={eleven_stab} style={eleven_style}"
        )
        tts = ElevenLabsTTSService(
            api_key=ELEVENLABS_API_KEY,
            voice_id=eleven_voice,
            model=eleven_model,
            sample_rate=int(os.getenv("ELEVEN_SAMPLE_RATE", "22050")),
            aggregate_sentences=True,
            params=ElevenLabsTTSService.InputParams(
                stability=eleven_stab,
                similarity_boost=eleven_sim,
                style=eleven_style,
                speed=eleven_speed,
                use_speaker_boost=False,
                auto_mode=True,
            ),
        )
        logger.info(f"ElevenLabs: voice={eleven_voice} model={eleven_model} format={eleven_format}")
    else:
        logger.info("TTS: using Nemotron TTS")
        tts = NemotronTTSService(
            server=os.getenv("TTS_SERVER_URL", "grpc.nvcf.nvidia.com:443"),
            api_key=NVIDIA_API_KEY,
            voice_id=os.getenv("TTS_VOICE_ID", "Magpie-Multilingual.EN-US.Aria"),
            model=os.getenv("TTS_MODEL_NAME", "magpie_tts_ensemble-Magpie-Multilingual"),
            language=os.getenv("TTS_LANGUAGE", "en-US"),
            sample_rate=22050,
            zero_shot_audio_prompt_file=(
                Path(os.getenv("ZERO_SHOT_AUDIO_PROMPT"))
                if os.getenv("ZERO_SHOT_AUDIO_PROMPT")
                else None
            ),
        )

    # ── Context aggregator ──────────────────────────────────────────────────
    enable_speculative_speech = (
        os.getenv("ENABLE_SPECULATIVE_SPEECH", "false").lower() == "true"
    )
    raw_chat_history = os.getenv("CHAT_HISTORY_LIMIT")
    try:
        chat_history_limit = int(raw_chat_history) if raw_chat_history is not None else 20
    except ValueError:
        logger.warning(f"Invalid CHAT_HISTORY_LIMIT {raw_chat_history!r}, falling back to 20")
        chat_history_limit = 20

    if enable_speculative_speech:
        context_aggregator = create_nvidia_context_aggregator(
            context, send_interims=True, chat_history_limit=chat_history_limit
        )
        tts_response_cacher = NvidiaTTSResponseCacher()
    else:
        context_aggregator = create_nvidia_context_aggregator(
            context, send_interims=False, chat_history_limit=chat_history_limit
        )
        tts_response_cacher = None

    session.last_active = time.time()

    event_broadcaster = TextEventBroadcaster(session.event_queue)

    # ── Pipeline ────────────────────────────────────────────────────────────
    #
    # Processor order:
    #   1. UserMessageResetProcessor — clears stale context before PlaybackGuard
    #   2. SemanticTurnDetector      — holds partial utterances until turn is complete
    #   3. PlaybackGuardProcessor    — blocks mic bleed while TTS is playing
    #   4. context_aggregator.user() — receives only clean, complete utterances
    #
    # Note: LLMResponseTruncator removed — system prompt already enforces
    #       1 sentence / 30 word limit at the LLM level, which is cleaner.
    #
    pipeline = Pipeline(
        [
            transport.input(),
            stt,                              # Speech → Text
            UserMessageResetProcessor(context),  # 1. clear stale fragments
            SemanticTurnDetector(),              # 2. semantic endpointing
            PlaybackGuardProcessor(),            # 3. block mic bleed during TTS
            context_aggregator.user(),           # 4. attach clean utterance
            llm,                              # Text → Text (NVIDIA NIM)
            event_broadcaster,                # Capture LLM response for frontend events
            tts,                              # Text → Speech (ElevenLabs / Nemotron)
            metrics_collector,
            *([tts_response_cacher] if tts_response_cacher else []),
            transport.output(),               # WebSocket audio out
            context_aggregator.assistant(),
        ]
    )
    session.pipeline = pipeline

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            allow_interruptions=True,
            enable_metrics=True,
            enable_usage_metrics=True,
            send_initial_empty_metrics=True,
            start_metadata={"stream_id": stream_id},
        ),
    )

    # ── Greeting — fires once per connection, guarded against double-fire ───
    _greeted = False

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        nonlocal _greeted
        if _greeted:
            logger.debug("on_client_connected fired again — skipping duplicate greeting")
            return
        _greeted = True

        greeting_already_added = any(
            m.get("role") == "system" and "Start the call" in m.get("content", "")
            for m in messages
        )

        if not greeting_already_added:
            messages.append({
                "role": "system",
                "content": "Start the call warmly. Say: Hi, is this a good time to talk? I am calling from your insurance provider about your policy.",
            })

        await task.queue_frames([LLMMessagesUpdateFrame(messages=messages, run_llm=True)])

    runner = PipelineRunner(handle_sigint=False)
    await runner.run(task)


# ---------------------------------------------------------------------------
# Background session cleanup
# ---------------------------------------------------------------------------
async def session_cleanup_loop():
    while True:
        session_manager.cleanup(ttl=1800)
        await asyncio.sleep(300)


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------
app = FastAPI(title="Voice Bot", description="NVIDIA NIM + ElevenLabs voice agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.websocket("/ws/{stream_id}")
async def websocket_endpoint(websocket: WebSocket, stream_id: str):
    await websocket.accept()
    logger.info(f"WebSocket connected — stream_id={stream_id}")
    try:
        with logger.contextualize(stream_id=stream_id):
            await run_bot(websocket, stream_id)
    except Exception as e:
        logger.error(f"Pipeline error for stream {stream_id}: {e}")
        await websocket.close(code=1000, reason="Internal Server Error")


@app.websocket("/ws/events/{stream_id}")
async def events_endpoint(websocket: WebSocket, stream_id: str):
    await websocket.accept()

    session = None
    for _ in range(20):
        session = session_manager.get(stream_id)
        if session:
            break
        await asyncio.sleep(0.5)

    if not session:
        await websocket.close(code=4004, reason="Session not found")
        return

    try:
        while True:
            try:
                event = await asyncio.wait_for(session.event_queue.get(), timeout=25)
                event["sentiment"] = analyze_sentiment(session.messages)
                await websocket.send_json(event)
            except asyncio.TimeoutError:
                await websocket.send_json({"type": "ping"})
    except Exception:
        pass


@app.on_event("startup")
async def startup():
    asyncio.create_task(session_cleanup_loop())
    tts_name = "ElevenLabs turbo" if USE_ELEVENLABS_TTS else "Nemotron TTS"
    logger.info(
        f"Voice bot started | LLM={NVIDIA_LLM_MODEL} | TTS={tts_name} "
        f"| max_tokens={LLM_MAX_TOKENS} "
        f"| speculative={os.getenv('ENABLE_SPECULATIVE_SPEECH', 'false')}"
    )


@app.get("/health")
def health():
    return {
        "status": "ok",
        "llm_model": NVIDIA_LLM_MODEL,
        "llm_endpoint": NVIDIA_LLM_URL,
        "llm_max_tokens": LLM_MAX_TOKENS,
        "tts": "elevenlabs_turbo" if USE_ELEVENLABS_TTS else "nemotron",
        "speculative_speech": os.getenv("ENABLE_SPECULATIVE_SPEECH", "false"),
        "vad_confidence": os.getenv("VAD_CONFIDENCE", "0.80"),
        "vad_stop_secs": os.getenv("VAD_STOP_SECS", "0.8"),
    }


@app.get("/metrics")
def metrics():
    return {"count": len(get_metrics()), "metrics": get_metrics()}


@app.get("/sessions")
def list_sessions():
    return {
        "count": len(session_manager.sessions),
        "sessions": [
            {
                "stream_id": sid,
                "message_count": len(
                    [m for m in s.messages if m["role"] in ("user", "assistant")]
                ),
                "created_at": s.created_at,
                "last_active": s.last_active,
            }
            for sid, s in session_manager.sessions.items()
        ],
    }


@app.get("/session/{stream_id}")
def get_session(stream_id: str):
    session = session_manager.get(stream_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    transcript = [
        {"role": m["role"], "content": m["content"]}
        for m in session.messages
        if m["role"] in ("user", "assistant") and isinstance(m.get("content"), str)
    ]

    return {
        "stream_id": stream_id,
        "sentiment": analyze_sentiment(session.messages),
        "transcript": transcript,
        "message_count": len(transcript),
        "created_at": session.created_at,
        "last_active": session.last_active,
    }


app.mount(
    "/static",
    StaticFiles(directory=os.getenv("STATIC_DIR", "./static")),
    name="static",
)


if __name__ == "__main__":
    uvicorn.run("bot:app", host="0.0.0.0", port=8100, workers=1, ws="websockets")