"""음성 인식 모듈. 녹음한 소리를 문장으로 바꾼다."""
import io
import wave

from openai import OpenAI

from voice_processing.settings import (
    API_TIMEOUT_SECONDS, SAMPLE_RATE, STT_LANGUAGE, STT_MODEL, load_api_key)


class STT:
    def __init__(self):
        self.client = OpenAI(api_key=load_api_key(), timeout=API_TIMEOUT_SECONDS)

    def speech2text(self, audio):
        """audio: 16kHz int16 배열"""
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(SAMPLE_RATE)
            wav.writeframes(audio.tobytes())
        transcript = self.client.audio.transcriptions.create(
            model=STT_MODEL, language=STT_LANGUAGE,
            file=("speech.wav", buffer.getvalue()))
        return transcript.text.strip()
