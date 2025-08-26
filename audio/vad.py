import numpy as np
import webrtcvad
from typing import List, Tuple
from utils.logger import setup_logger

logger = setup_logger(__name__)

class VoiceActivityDetector:
    def __init__(self, sample_rate: int = 16000, aggressiveness: int = 2):
        self.sample_rate = sample_rate
        self.aggressiveness = aggressiveness
        self.vad = webrtcvad.Vad(aggressiveness)
        
        # WebRTC VAD only supports specific sample rates
        self.supported_rates = [8000, 16000, 32000, 48000]
        if sample_rate not in self.supported_rates:
            logger.warning(f"Sample rate {sample_rate} not supported by WebRTC VAD. Using energy-based detection.")
            self.use_webrtc = False
        else:
            self.use_webrtc = True
    
    def is_speech(self, audio_chunk: np.ndarray) -> bool:
        if self.use_webrtc:
            return self._webrtc_vad(audio_chunk)
        else:
            return self._energy_vad(audio_chunk)
    
    def _webrtc_vad(self, audio_chunk: np.ndarray) -> bool:
        # Convert to 16-bit PCM
        if audio_chunk.dtype != np.int16:
            audio_chunk = (audio_chunk * 32767).astype(np.int16)
        
        # WebRTC VAD requires specific frame sizes (10, 20, or 30 ms)
        frame_duration = 30  # ms
        frame_size = int(self.sample_rate * frame_duration / 1000)
        
        if len(audio_chunk) < frame_size:
            return False
        
        # Process in frames
        speech_frames = 0
        total_frames = 0
        
        for i in range(0, len(audio_chunk) - frame_size + 1, frame_size):
            frame = audio_chunk[i:i + frame_size]
            try:
                if self.vad.is_speech(frame.tobytes(), self.sample_rate):
                    speech_frames += 1
                total_frames += 1
            except Exception as e:
                logger.debug(f"WebRTC VAD error: {e}")
                return self._energy_vad(audio_chunk)
        
        # Consider speech if more than 30% of frames contain speech
        return total_frames > 0 and (speech_frames / total_frames) > 0.3
    
    def _energy_vad(self, audio_chunk: np.ndarray, threshold: float = 0.01) -> bool:
        # Simple energy-based voice activity detection
        if len(audio_chunk) == 0:
            return False
        
        # Calculate RMS energy
        energy = np.sqrt(np.mean(audio_chunk ** 2))
        
        # Adaptive threshold based on recent audio history
        return energy > threshold
    
    def detect_speech_segments(self, audio: np.ndarray, 
                             min_speech_duration: float = 0.5,
                             min_silence_duration: float = 0.3) -> List[Tuple[int, int]]:
        """Detect continuous speech segments in audio"""
        frame_duration = 0.03  # 30ms frames
        frame_size = int(self.sample_rate * frame_duration)
        
        speech_frames = []
        for i in range(0, len(audio) - frame_size + 1, frame_size):
            frame = audio[i:i + frame_size]
            speech_frames.append(self.is_speech(frame))
        
        # Find speech segments
        segments = []
        in_speech = False
        speech_start = 0
        
        min_speech_frames = int(min_speech_duration / frame_duration)
        min_silence_frames = int(min_silence_duration / frame_duration)
        
        for i, is_speech in enumerate(speech_frames):
            if is_speech and not in_speech:
                speech_start = i
                in_speech = True
            elif not is_speech and in_speech:
                speech_length = i - speech_start
                if speech_length >= min_speech_frames:
                    start_sample = speech_start * frame_size
                    end_sample = i * frame_size
                    segments.append((start_sample, end_sample))
                in_speech = False
        
        # Handle case where speech continues to end
        if in_speech:
            speech_length = len(speech_frames) - speech_start
            if speech_length >= min_speech_frames:
                start_sample = speech_start * frame_size
                end_sample = len(audio)
                segments.append((start_sample, end_sample))
        
        return segments