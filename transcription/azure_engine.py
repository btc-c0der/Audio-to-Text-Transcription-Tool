import azure.cognitiveservices.speech as speechsdk
import numpy as np
import io
import wave
from typing import Dict, Any, Optional, List
from .base_engine import BaseTranscriptionEngine, TranscriptionResult
from utils.logger import setup_logger

logger = setup_logger(__name__)

class AzureEngine(BaseTranscriptionEngine):
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.subscription_key = config.get('subscription_key')
        self.region = config.get('region', 'eastus')
        self.language = config.get('language', 'en-US')
        self.speech_config = None
    
    def initialize(self) -> None:
        if not self.subscription_key:
            raise ValueError("Azure subscription key is required")
        
        try:
            self.speech_config = speechsdk.SpeechConfig(
                subscription=self.subscription_key,
                region=self.region
            )
            self.speech_config.speech_recognition_language = self.language
            self.is_initialized = True
            logger.info("Azure Speech Services engine initialized")
        except Exception as e:
            logger.error(f"Failed to initialize Azure Speech Services: {e}")
            raise
    
    def _numpy_to_wav_bytes(self, audio: np.ndarray, sample_rate: int) -> bytes:
        """Convert numpy array to WAV bytes"""
        if audio.dtype != np.int16:
            if audio.dtype == np.float32 or audio.dtype == np.float64:
                audio = (audio * 32767).astype(np.int16)
            else:
                audio = audio.astype(np.int16)
        
        wav_buffer = io.BytesIO()
        with wave.open(wav_buffer, 'wb') as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(audio.tobytes())
        
        wav_buffer.seek(0)
        return wav_buffer.read()
    
    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> TranscriptionResult:
        if not self.is_initialized:
            self.initialize()
        
        try:
            # Convert audio to WAV format
            wav_data = self._numpy_to_wav_bytes(audio, sample_rate)
            
            # Create audio input stream
            audio_stream = speechsdk.audio.PushAudioInputStream()
            audio_config = speechsdk.audio.AudioConfig(stream=audio_stream)
            
            # Create speech recognizer
            speech_recognizer = speechsdk.SpeechRecognizer(
                speech_config=self.speech_config,
                audio_config=audio_config
            )
            
            # Push audio data
            audio_stream.write(wav_data)
            audio_stream.close()
            
            # Perform recognition
            result = speech_recognizer.recognize_once()
            
            if result.reason == speechsdk.ResultReason.RecognizedSpeech:
                # Extract confidence if available
                confidence = 1.0
                if hasattr(result, 'properties'):
                    confidence_str = result.properties.get(speechsdk.PropertyId.SpeechServiceResponse_JsonResult)
                    if confidence_str:
                        import json
                        try:
                            json_result = json.loads(confidence_str)
                            if 'NBest' in json_result and len(json_result['NBest']) > 0:
                                confidence = json_result['NBest'][0].get('Confidence', 1.0)
                        except:
                            pass
                
                return TranscriptionResult(
                    text=result.text.strip(),
                    confidence=confidence,
                    language=self.language
                )
            
            elif result.reason == speechsdk.ResultReason.NoMatch:
                logger.debug("Azure Speech Recognition: No speech could be recognized")
                return TranscriptionResult(text="", confidence=0.0)
            
            elif result.reason == speechsdk.ResultReason.Canceled:
                cancellation_details = result.cancellation_details
                logger.error(f"Azure Speech Recognition canceled: {cancellation_details.reason}")
                if cancellation_details.error_details:
                    logger.error(f"Error details: {cancellation_details.error_details}")
                return TranscriptionResult(text="", confidence=0.0)
        
        except Exception as e:
            logger.error(f"Azure transcription failed: {e}")
            return TranscriptionResult(text="", confidence=0.0)
    
    def transcribe_streaming(self, audio_chunk: np.ndarray, sample_rate: int = 16000) -> Optional[str]:
        # Azure supports streaming, but implementing it requires more complex setup
        # For now, use regular transcription
        result = self.transcribe(audio_chunk, sample_rate)
        return result.text if result.confidence > 0 else None
    
    def supports_streaming(self) -> bool:
        return True  # Azure does support streaming, but not implemented in this simple version
    
    def get_supported_languages(self) -> List[str]:
        return [
            "ar-AE", "ar-BH", "ar-DZ", "ar-EG", "ar-IQ", "ar-JO", "ar-KW", "ar-LB",
            "ar-LY", "ar-MA", "ar-OM", "ar-PS", "ar-QA", "ar-SA", "ar-SY", "ar-TN",
            "ar-YE", "bg-BG", "ca-ES", "cs-CZ", "da-DK", "de-AT", "de-CH", "de-DE",
            "el-GR", "en-AU", "en-CA", "en-GB", "en-HK", "en-IE", "en-IN", "en-NZ",
            "en-PH", "en-SG", "en-US", "en-ZA", "es-AR", "es-BO", "es-CL", "es-CO",
            "es-CR", "es-CU", "es-DO", "es-EC", "es-ES", "es-GQ", "es-GT", "es-HN",
            "es-MX", "es-NI", "es-PA", "es-PE", "es-PR", "es-PY", "es-SV", "es-US",
            "es-UY", "es-VE", "et-EE", "eu-ES", "fi-FI", "fr-BE", "fr-CA", "fr-CH",
            "fr-FR", "ga-IE", "gl-ES", "he-IL", "hi-IN", "hr-HR", "hu-HU", "id-ID",
            "it-CH", "it-IT", "ja-JP", "ko-KR", "lt-LT", "lv-LV", "ms-MY", "mt-MT",
            "nb-NO", "nl-BE", "nl-NL", "pl-PL", "pt-BR", "pt-PT", "ro-RO", "ru-RU",
            "sk-SK", "sl-SI", "sv-SE", "th-TH", "tr-TR", "uk-UA", "vi-VN", "zh-CN",
            "zh-HK", "zh-TW"
        ]