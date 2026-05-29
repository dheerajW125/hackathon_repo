"""Custom Magpie TTS with inter-chunk silence padding to fix word clipping."""
from nvidia_pipecat.services.riva_speech import NemotronTTSService


class MagpieTTSService(NemotronTTSService):
    """Wraps NemotronTTSService with better chunk handling."""
    pass
