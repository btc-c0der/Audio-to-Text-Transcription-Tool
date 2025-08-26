import numpy as np
import librosa
from scipy import signal
from typing import Tuple
from utils.logger import setup_logger

logger = setup_logger(__name__)

class AudioProcessor:
    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
    
    def normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        if len(audio) == 0:
            return audio
        
        # Normalize to [-1, 1] range
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            return audio / max_val
        return audio
    
    def reduce_noise(self, audio: np.ndarray, noise_factor: float = 0.1) -> np.ndarray:
        # Simple spectral subtraction for noise reduction
        if len(audio) < 1024:
            return audio
        
        # Estimate noise from first 0.5 seconds
        noise_sample_size = min(len(audio) // 4, self.sample_rate // 2)
        noise_spectrum = np.abs(np.fft.fft(audio[:noise_sample_size]))
        
        # Apply spectral subtraction
        audio_fft = np.fft.fft(audio)
        audio_spectrum = np.abs(audio_fft)
        phase = np.angle(audio_fft)
        
        # Subtract noise spectrum
        clean_spectrum = audio_spectrum - noise_factor * noise_spectrum[:len(audio_spectrum)]
        clean_spectrum = np.maximum(clean_spectrum, 0.1 * audio_spectrum)
        
        # Reconstruct audio
        clean_fft = clean_spectrum * np.exp(1j * phase)
        return np.real(np.fft.ifft(clean_fft))
    
    def trim_silence(self, audio: np.ndarray, threshold: float = 0.01) -> np.ndarray:
        # Remove leading and trailing silence
        if len(audio) == 0:
            return audio
        
        # Find non-silent regions
        energy = np.abs(audio)
        non_silent = energy > threshold * np.max(energy)
        
        if not np.any(non_silent):
            return audio
        
        # Find start and end of non-silent region
        indices = np.where(non_silent)[0]
        start_idx = max(0, indices[0] - int(0.1 * self.sample_rate))  # Keep 0.1s before
        end_idx = min(len(audio), indices[-1] + int(0.1 * self.sample_rate))  # Keep 0.1s after
        
        return audio[start_idx:end_idx]
    
    def apply_bandpass_filter(self, audio: np.ndarray, low_freq: int = 300, high_freq: int = 3400) -> np.ndarray:
        # Apply bandpass filter for speech frequencies
        nyquist = self.sample_rate / 2
        low = low_freq / nyquist
        high = high_freq / nyquist
        
        if high >= 1.0:
            high = 0.99
        
        b, a = signal.butter(4, [low, high], btype='band')
        return signal.filtfilt(b, a, audio)
    
    def process_audio(self, audio: np.ndarray, normalize: bool = True, 
                     noise_reduction: bool = True, trim: bool = True, 
                     bandpass: bool = True) -> np.ndarray:
        processed = audio.copy()
        
        if bandpass:
            processed = self.apply_bandpass_filter(processed)
        
        if noise_reduction:
            processed = self.reduce_noise(processed)
        
        if normalize:
            processed = self.normalize_audio(processed)
        
        if trim:
            processed = self.trim_silence(processed)
        
        return processed