import pyaudio
import numpy as np
import threading
import queue
from typing import Optional, Callable, Generator
from utils.logger import setup_logger

logger = setup_logger(__name__)

class AudioCapture:
    def __init__(self, sample_rate: int = 16000, chunk_size: int = 1024, 
                 channels: int = 1, format_type: str = "int16", device_index: Optional[int] = None):
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.channels = channels
        self.format_type = format_type
        self.device_index = device_index
        
        self.audio = pyaudio.PyAudio()
        self.stream = None
        self.is_recording = False
        self.audio_queue = queue.Queue()
        
        self._format_map = {
            "int16": pyaudio.paInt16,
            "int32": pyaudio.paInt32,
            "float32": pyaudio.paFloat32
        }
    
    def list_devices(self) -> list:
        devices = []
        for i in range(self.audio.get_device_count()):
            info = self.audio.get_device_info_by_index(i)
            if info['maxInputChannels'] > 0:
                devices.append({
                    'index': i,
                    'name': info['name'],
                    'channels': info['maxInputChannels'],
                    'sample_rate': info['defaultSampleRate']
                })
        return devices
    
    def start_recording(self) -> None:
        if self.is_recording:
            return
        
        try:
            self.stream = self.audio.open(
                format=self._format_map[self.format_type],
                channels=self.channels,
                rate=self.sample_rate,
                input=True,
                input_device_index=self.device_index,
                frames_per_buffer=self.chunk_size,
                stream_callback=self._audio_callback
            )
            self.is_recording = True
            self.stream.start_stream()
            logger.info("Recording started")
        except Exception as e:
            logger.error(f"Failed to start recording: {e}")
            raise
    
    def stop_recording(self) -> None:
        if not self.is_recording:
            return
        
        self.is_recording = False
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        logger.info("Recording stopped")
    
    def _audio_callback(self, in_data, frame_count, time_info, status):
        if status:
            logger.warning(f"Audio callback status: {status}")
        
        audio_data = np.frombuffer(in_data, dtype=np.int16 if self.format_type == "int16" else np.float32)
        self.audio_queue.put(audio_data)
        return (None, pyaudio.paContinue)
    
    def get_audio_stream(self) -> Generator[np.ndarray, None, None]:
        while self.is_recording or not self.audio_queue.empty():
            try:
                audio_chunk = self.audio_queue.get(timeout=0.1)
                yield audio_chunk
            except queue.Empty:
                continue
    
    def record_chunk(self) -> Optional[np.ndarray]:
        if not self.is_recording:
            return None
        try:
            return self.audio_queue.get(timeout=1.0)
        except queue.Empty:
            return None
    
    def __del__(self):
        self.stop_recording()
        if hasattr(self, 'audio'):
            self.audio.terminate()