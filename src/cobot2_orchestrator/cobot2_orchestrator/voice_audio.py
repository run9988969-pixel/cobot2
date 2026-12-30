"""순수 Python 선택적 마이크 캡처 · 에너지 VAD · Whisper STT 모듈.

설계 원칙:
  - `rclpy`, `PyQt5` 등 ROS 2 / GUI 의존성을 전혀 import하지 않습니다.
  - `sounddevice`, `openai`는 실제 활성화 시점에만 지연 import하므로,
    마이크/API 키가 없는 환경에서도 CLI 입력 경로(`/voice/submit_utterance`)가 100% 동작합니다.
  - API 키는 오직 런타임 환경변수(`api_key_env`, 기본 `OPENAI_API_KEY`)에서만 읽고
    로그·예외·파일 어디에도 기록하지 않습니다.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import io
import os
import queue
import threading
import time
from typing import Callable, Deque, List, Optional, Protocol
import wave

import numpy as np


@dataclass(frozen=True)
class VoiceAudioConfig:
    """마이크 캡처·VAD·STT 런타임 설정."""

    sample_rate_hz: int = 16000
    channels: int = 1
    chunk_ms: int = 100
    pre_roll_chunks: int = 2
    rms_speech_threshold: float = 0.015
    min_speech_s: float = 0.35
    end_silence_s: float = 0.70
    max_utterance_s: float = 8.0
    stt_model: str = "whisper-1"
    stt_language: str = "ko"
    stt_prompt: str = "이거, 저거, 가져다 줘, 옮겨줘, 눌러줘, 복귀, 사과, 컵, 물병, 리모컨, 스톱"
    api_key_env: str = "OPENAI_API_KEY"
    device: Optional[str] = None
    timeout_s: float = 10.0


@dataclass(frozen=True)
class UtteranceSegment:
    """VAD로 분리된 단일 발화 WAV 세그먼트."""

    wav_bytes: bytes
    duration_s: float
    peak_rms: float


class SpeechTranscriber(Protocol):
    """STT 백엔드 공통 인터페이스."""

    def transcribe(self, segment: UtteranceSegment) -> str:
        """WAV 세그먼트를 텍스트로 전사합니다."""
        ...


class LlmNormalizer(Protocol):
    """선택적 LLM 의도 정규화 인터페이스 (규칙 파서 미매칭 시 보조)."""

    def normalize(self, text: str) -> str:
        """자유 발화를 규칙 파서가 인식 가능한 간결한 명령 문장으로 정규화합니다."""
        ...


def pcm_float32_to_wav_bytes(samples: np.ndarray, sample_rate_hz: int) -> bytes:
    """모노 float32(-1.0~1.0) PCM 배열을 16-bit PCM WAV 바이트로 인코딩합니다."""
    clipped = np.clip(samples.astype(np.float32, copy=False).reshape(-1), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate_hz))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def compute_rms(samples: np.ndarray) -> float:
    """float32 PCM 청크의 RMS 에너지 계산."""
    arr = samples.astype(np.float32, copy=False).reshape(-1)
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(arr * arr)))


class EnergyVadSegmenter:
    """결정론적 에너지 기반 발화 구간 분리기(VAD).

    불변식:
      - 무음 구간만 입력되면 세그먼트를 생성하지 않습니다.
      - `min_speech_s` 미만 짧은 충격음/잡음은 폐기합니다.
      - 발화 직전 `pre_roll_chunks`를 붙여 첫 음절("이-") 손실을 방지합니다.
      - `end_silence_s` 무음 지속 또는 `max_utterance_s` 도달 시 즉시 세그먼트를 방출하고 상태를 초기화합니다.
    """

    def __init__(self, config: VoiceAudioConfig) -> None:
        self._cfg = config
        self._pre_roll: Deque[np.ndarray] = deque(maxlen=max(0, int(config.pre_roll_chunks)))
        self._chunks: List[np.ndarray] = []
        self._in_speech = False
        self._speech_samples = 0
        self._silence_samples = 0
        self._total_samples = 0
        self._peak_rms = 0.0

    def reset(self) -> None:
        """내부 버퍼와 상태를 완전히 초기화합니다."""
        self._pre_roll.clear()
        self._chunks.clear()
        self._in_speech = False
        self._speech_samples = 0
        self._silence_samples = 0
        self._total_samples = 0
        self._peak_rms = 0.0

    def _finalize(self) -> Optional[UtteranceSegment]:
        sr = max(1, int(self._cfg.sample_rate_hz))
        speech_s = self._speech_samples / float(sr)
        total_s = self._total_samples / float(sr)
        peak = self._peak_rms
        chunks = self._chunks
        self._chunks = []
        self._in_speech = False
        self._speech_samples = 0
        self._silence_samples = 0
        self._total_samples = 0
        self._peak_rms = 0.0
        self._pre_roll.clear()

        if not chunks or speech_s < float(self._cfg.min_speech_s):
            return None
        audio = np.concatenate(chunks, axis=0)
        return UtteranceSegment(
            wav_bytes=pcm_float32_to_wav_bytes(audio, sr),
            duration_s=round(total_s, 3),
            peak_rms=round(peak, 4),
        )

    def push_chunk(self, chunk_f32: np.ndarray) -> Optional[UtteranceSegment]:
        """PCM 청크 1개를 입력하고, 발화가 종료된 경우 `UtteranceSegment`를 반환합니다."""
        mono = chunk_f32.astype(np.float32, copy=False).reshape(-1)
        if mono.size == 0:
            return None

        sr = max(1, int(self._cfg.sample_rate_hz))
        rms = compute_rms(mono)
        is_voiced = rms >= float(self._cfg.rms_speech_threshold)

        if not self._in_speech:
            if not is_voiced:
                self._pre_roll.append(mono.copy())
                return None
            # 발화 시작: pre-roll을 먼저 붙여서 첫 음절 클리핑 방지
            self._in_speech = True
            self._chunks = list(self._pre_roll)
            self._pre_roll.clear()
            self._total_samples = sum(c.size for c in self._chunks)
            self._speech_samples = 0
            self._silence_samples = 0
            self._peak_rms = rms

        self._chunks.append(mono.copy())
        self._total_samples += mono.size
        if rms > self._peak_rms:
            self._peak_rms = rms

        if is_voiced:
            self._speech_samples += mono.size
            self._silence_samples = 0
        else:
            self._silence_samples += mono.size

        silence_s = self._silence_samples / float(sr)
        total_s = self._total_samples / float(sr)
        if silence_s >= float(self._cfg.end_silence_s) or total_s >= float(self._cfg.max_utterance_s):
            return self._finalize()
        return None


class FakeTranscriber:
    """오프라인 단위/통합 테스트용 결정론적 STT 더블."""

    def __init__(self, script: Optional[List[str]] = None) -> None:
        self._script = list(script or [])
        self.calls: List[UtteranceSegment] = []

    def transcribe(self, segment: UtteranceSegment) -> str:
        self.calls.append(segment)
        if not self._script:
            return ""
        return self._script.pop(0)


class OpenAIWhisperTranscriber:
    """OpenAI Whisper API 기반 STT 백엔드 (API 키는 환경변수에서만 읽음)."""

    def __init__(self, config: VoiceAudioConfig) -> None:
        self._cfg = config
        api_key = os.environ.get(config.api_key_env, "").strip()
        if not api_key:
            raise RuntimeError(
                f"환경변수 {config.api_key_env}가 설정되어 있지 않습니다. "
                "Whisper STT 활성화 전 로컬 환경변수로 주입하세요."
            )
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key, timeout=float(config.timeout_s))

    def transcribe(self, segment: UtteranceSegment) -> str:
        bio = io.BytesIO(segment.wav_bytes)
        bio.name = "utterance.wav"
        resp = self._client.audio.transcriptions.create(
            model=self._cfg.stt_model,
            file=bio,
            language=self._cfg.stt_language,
            prompt=self._cfg.stt_prompt,
        )
        return str(getattr(resp, "text", "") or "").strip()


class OpenAILlmNormalizer:
    """선택적 LLM 명령 정규화기 (규칙 파서 미매칭 시에만 보조 호출, 기본 비활성)."""

    _SYSTEM_PROMPT = (
        "너는 협동로봇 음성 명령 정규화기다. 사용자의 한국어 발화를 아래 표준 표현 중 가장 가까운 "
        "간결한 한 문장으로만 변환한다. 해당하지 않으면 빈 문자열을 반환한다. 설명 금지.\n"
        "- 대상: 이거, 사과, 오렌지, 바나나, 컵, 물병, 해머, 드라이버, 렌치, 버튼, 리모컨, 폰\n"
        "- 목적지: 저기, 1번, 2번, 3번, 트레이\n"
        "- 행동: 가져다 줘, 옮겨줘, 눌러줘, 복귀, 스톱"
    )

    def __init__(self, *, model: str = "gpt-4o-mini", api_key_env: str = "OPENAI_API_KEY", timeout_s: float = 6.0) -> None:
        api_key = os.environ.get(api_key_env, "").strip()
        if not api_key:
            raise RuntimeError(
                f"환경변수 {api_key_env}가 설정되어 있지 않아 LLM 보조 정규화를 활성화할 수 없습니다."
            )
        from openai import OpenAI

        self._model = str(model)
        self._client = OpenAI(api_key=api_key, timeout=float(timeout_s))

    def normalize(self, text: str) -> str:
        raw = str(text or "").strip()
        if not raw:
            return ""
        resp = self._client.chat.completions.create(
            model=self._model,
            temperature=0.0,
            max_tokens=48,
            messages=[
                {"role": "system", "content": self._SYSTEM_PROMPT},
                {"role": "user", "content": raw},
            ],
        )
        choices = getattr(resp, "choices", None) or []
        if not choices:
            return ""
        content = getattr(choices[0].message, "content", "") or ""
        return str(content).strip()


class MicCaptureWorker:
    """백그라운드 스레드 기반 마이크 캡처 -> VAD -> STT 파이프라인.

    ROS 2 콜백 스레드와 완전히 분리되어 네트워크 STT 대기 중에도 노드 응답성을 유지합니다.
    """

    def __init__(
        self,
        config: VoiceAudioConfig,
        transcriber: SpeechTranscriber,
        on_transcript: Callable[[str, UtteranceSegment], None],
        *,
        on_error: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._cfg = config
        self._transcriber = transcriber
        self._on_transcript = on_transcript
        self._on_error = on_error
        self._vad = EnergyVadSegmenter(config)
        self._chunk_q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=128)
        self._stop_evt = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._stream = None

    def _report_error(self, msg: str) -> None:
        if self._on_error is not None:
            self._on_error(msg)

    def push_external_chunk(self, chunk_f32: np.ndarray) -> None:
        """테스트/외부 오디오 소스를 마이크 콜백과 동일한 큐 경로에 주입합니다."""
        try:
            self._chunk_q.put_nowait(chunk_f32.astype(np.float32, copy=True).reshape(-1))
        except queue.Full:
            pass

    def _worker_loop(self) -> None:
        while not self._stop_evt.is_set() or not self._chunk_q.empty():
            try:
                chunk = self._chunk_q.get(timeout=0.1)
            except queue.Empty:
                continue
            seg = self._vad.push_chunk(chunk)
            if seg is None:
                continue
            try:
                text = str(self._transcriber.transcribe(seg) or "").strip()
            except Exception as exc:
                self._report_error(f"STT 전사 실패: {type(exc).__name__}: {exc}")
                continue
            if text:
                try:
                    self._on_transcript(text, seg)
                except Exception as exc:
                    self._report_error(f"전사 콜백 처리 실패: {type(exc).__name__}: {exc}")

    def start(self, *, open_mic_device: bool = True) -> None:
        """캡처 워커 스레드를 시작합니다 (`open_mic_device=False`면 테스트 주입 전용)."""
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._stop_evt.clear()
        self._vad.reset()

        if open_mic_device:
            import sounddevice as sd

            blocksize = max(1, int(self._cfg.sample_rate_hz * self._cfg.chunk_ms / 1000))
            device_arg: Optional[object] = None
            if self._cfg.device is not None and str(self._cfg.device).strip() != "":
                raw_dev = str(self._cfg.device).strip()
                device_arg = int(raw_dev) if raw_dev.isdigit() else raw_dev

            def _audio_cb(indata, _frames, _time_info, status) -> None:
                if status:
                    self._report_error(f"오디오 입력 상태 경고: {status}")
                self.push_external_chunk(indata[:, 0])

            self._stream = sd.InputStream(
                samplerate=int(self._cfg.sample_rate_hz),
                channels=int(self._cfg.channels),
                dtype="float32",
                blocksize=blocksize,
                device=device_arg,
                callback=_audio_cb,
            )
            self._stream.start()

        self._worker_thread = threading.Thread(target=self._worker_loop, name="voice_mic_worker", daemon=True)
        self._worker_thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        """마이크 스트림과 워커 스레드를 안전하게 종료합니다."""
        self._stop_evt.set()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=max(0.1, float(timeout_s)))
            self._worker_thread = None


def create_default_transcriber(backend: str, config: VoiceAudioConfig) -> SpeechTranscriber:
    """STT 백엔드 이름으로 전사기를 생성합니다."""
    key = str(backend or "openai_whisper").strip().lower()
    if key == "openai_whisper":
        return OpenAIWhisperTranscriber(config)
    raise ValueError(f"지원하지 않는 STT 백엔드입니다: {backend!r} (openai_whisper)")
