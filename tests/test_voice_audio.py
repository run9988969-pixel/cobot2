"""Unit 3 검증 테스트: 선택적 마이크 캡처(`voice_audio.py`) · VAD · STT · `VoiceGatewayNode` 연동.

검증 범위:
  1. 정적 경계 검사: `voice_audio.py`는 `rclpy`, `PyQt5`, `subprocess`, `/dev/shm`, 하드코딩 API 키 비포함.
  2. `EnergyVadSegmenter` 단위 테스트: 무음 무시, 짧은 잡음 폐기, pre-roll 포함 정상 발화 분리,
     최대 길이 강제 분할 및 `reset()` 후 2회차 격리(`Cycle 1 -> Reset -> Cycle 2`).
  3. `OpenAIWhisperTranscriber` 누락 키 예외 처리(키 값 미노출 확인).
  4. `MicCaptureWorker` 외부 PCM 주입 -> `FakeTranscriber` -> 전사 콜백 종단 확인.
  5. 라이브 ROS 2 `VoiceGatewayNode` 통합 (`ROS_DOMAIN_ID=99`, `LOCALHOST` 격리):
     - 기본값(`enable_mic=false`)에서 CLI `/voice/submit_utterance` 정상 동작
     - `_handle_transcript` 경유 `mic_whisper` 발화가 동일한 `/voice/events` 순서 계약을 따름
     - 선택적 LLM 보조 정규화(`LlmNormalizer` 더블)가 규칙 미매칭 발화에만 개입하고 표준 `VoiceEvent` 발행
"""

from __future__ import annotations

import ast
import io
import json
import os
from pathlib import Path
import threading
import time
import wave

import numpy as np
import pytest

from cobot2_orchestrator.voice_audio import (
    EnergyVadSegmenter,
    FakeTranscriber,
    MicCaptureWorker,
    OpenAIWhisperTranscriber,
    VoiceAudioConfig,
)
from cobot2_orchestrator.voice_parser import KIND_COMMAND, KIND_END, KIND_OBJECT

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_PATH = REPO_ROOT / "runs" / "voice_audio_unit3_verify_20261230.json"


def _tone(sr: int, duration_s: float, amp: float, freq_hz: float = 220.0) -> np.ndarray:
    n = int(round(sr * duration_s))
    t = np.arange(n, dtype=np.float32) / float(sr)
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def _silence(sr: int, duration_s: float) -> np.ndarray:
    return np.zeros(int(round(sr * duration_s)), dtype=np.float32)


# ---------------------------------------------------------------------------
# 1. 정적 경계 검사
# ---------------------------------------------------------------------------
def test_voice_audio_layer_hygiene():
    path = REPO_ROOT / "src/cobot2_orchestrator/cobot2_orchestrator/voice_audio.py"
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])

    for bad in ("rclpy", "PyQt5", "PySide6", "subprocess"):
        assert bad not in roots, f"voice_audio.py에 금지된 의존성이 있습니다: {bad}"
    for token in ("/dev/shm", "sk-proj-", "/home/", "co_op_2_ws"):
        assert token not in src, f"voice_audio.py에 금지된 문자열이 있습니다: {token}"


# ---------------------------------------------------------------------------
# 2. 순수 Python VAD 테스트
# ---------------------------------------------------------------------------
def test_vad_silence_noise_speech_and_reset_isolation():
    cfg = VoiceAudioConfig(
        sample_rate_hz=16000,
        chunk_ms=100,
        pre_roll_chunks=2,
        rms_speech_threshold=0.02,
        min_speech_s=0.30,
        end_silence_s=0.40,
        max_utterance_s=1.20,
    )
    vad = EnergyVadSegmenter(cfg)
    sr = cfg.sample_rate_hz
    chunk_n = sr // 10

    def feed(samples: np.ndarray):
        outs = []
        for i in range(0, samples.size, chunk_n):
            seg = vad.push_chunk(samples[i : i + chunk_n])
            if seg is not None:
                outs.append(seg)
        return outs

    # (A) 무음만 입력 -> 방출 없음
    assert feed(_silence(sr, 0.8)) == []

    # (B) 짧은 충격음(0.1s) + 무음 -> min_speech_s(0.3s) 미만 폐기
    assert feed(np.concatenate([_tone(sr, 0.1, 0.2), _silence(sr, 0.6)])) == []

    # (C) Cycle 1 정상 발화(pre-roll 0.2s + 0.5s + silence 0.5s) -> 유효 16-bit WAV 방출
    segs1 = feed(np.concatenate([_silence(sr, 0.3), _tone(sr, 0.5, 0.15), _silence(sr, 0.5)]))
    assert len(segs1) == 1
    seg1 = segs1[0]
    with wave.open(io.BytesIO(seg1.wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == sr
        assert wf.getnframes() >= int(sr * 0.9)  # pre-roll 포함 확인

    # (D) Reset 후 Cycle 2 최대 길이 강제 분할
    vad.reset()
    segs2 = feed(_tone(sr, 1.4, 0.12))
    assert len(segs2) == 1
    assert segs2[0].duration_s <= 1.25


def test_openai_transcriber_requires_env_key(monkeypatch):
    cfg = VoiceAudioConfig(api_key_env="COBOT2_UNIT3_MISSING_KEY")
    monkeypatch.delenv("COBOT2_UNIT3_MISSING_KEY", raising=False)
    with pytest.raises(RuntimeError, match="COBOT2_UNIT3_MISSING_KEY"):
        OpenAIWhisperTranscriber(cfg)


def test_mic_worker_external_pcm_to_callback():
    cfg = VoiceAudioConfig(
        sample_rate_hz=16000,
        chunk_ms=100,
        rms_speech_threshold=0.02,
        min_speech_s=0.30,
        end_silence_s=0.40,
    )
    fake_stt = FakeTranscriber(script=["이거 가져다 줘"])
    received = []
    evt = threading.Event()
    errors = []

    def _on_tx(text, seg):
        received.append((text, seg.duration_s, len(seg.wav_bytes)))
        evt.set()

    worker = MicCaptureWorker(cfg, fake_stt, _on_tx, on_error=errors.append)
    worker.start(open_mic_device=False)
    try:
        sr = cfg.sample_rate_hz
        audio = np.concatenate([_silence(sr, 0.2), _tone(sr, 0.4, 0.15), _silence(sr, 0.5)])
        step = sr // 10
        for i in range(0, audio.size, step):
            worker.push_external_chunk(audio[i : i + step])
        assert evt.wait(timeout=2.0), "VAD -> FakeTranscriber 콜백이 도착하지 않았습니다."
    finally:
        worker.stop()

    assert not errors
    assert len(received) == 1
    assert received[0][0] == "이거 가져다 줘"
    assert received[0][2] > 1000


# ---------------------------------------------------------------------------
# 3. 라이브 ROS 2 VoiceGatewayNode 통합 테스트 (LOCALHOST 격리)
# ---------------------------------------------------------------------------
class _StubNormalizer:
    def normalize(self, text: str) -> str:
        return "이거 가져다 줘" if "목말라" in text else ""


def test_live_voice_gateway_cli_and_mic_transcript_share_contract():
    os.environ.setdefault("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    import rclpy
    from cobot2_msgs.msg import VoiceEvent
    from cobot2_msgs.srv import SubmitUtterance
    from cobot2_orchestrator.voice_gateway_node import VoiceGatewayNode
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node

    rclpy.init()
    gw = None
    cli = None
    ex = None
    spin_t = None
    received_events = []
    lock = threading.Lock()

    try:
        gw = VoiceGatewayNode()
        cli = Node("test_voice_gateway_unit3_client")

        def _on_ev(msg: VoiceEvent):
            with lock:
                received_events.append(
                    (msg.utterance_id, msg.seq, msg.kind, msg.is_deictic, msg.canonical, msg.source)
                )

        cli.create_subscription(VoiceEvent, "/voice/events", _on_ev, 30)
        srv = cli.create_client(SubmitUtterance, "/voice/submit_utterance")

        ex = MultiThreadedExecutor(num_threads=3)
        ex.add_node(gw)
        ex.add_node(cli)
        spin_t = threading.Thread(target=ex.spin, daemon=True)
        spin_t.start()

        assert gw._mic_worker is None, "기본값 enable_mic=false에서는 마이크 워커가 비활성이어야 합니다."
        assert gw._llm_normalizer is None, "기본값 enable_llm_fallback=false여야 합니다."
        assert srv.wait_for_service(timeout_sec=5.0)

        # (A) 기존 CLI 서비스 경로 확인
        req = SubmitUtterance.Request()
        req.text = "이거 가져다 줘"
        req.source = "cli_unit3"
        fut = srv.call_async(req)
        t_end = time.monotonic() + 3.0
        while not fut.done() and time.monotonic() < t_end:
            time.sleep(0.02)
        assert fut.done() and fut.result().accepted
        uid_cli = fut.result().utterance_id

        # (B) 마이크 전사 경로 확인 (동일 VoiceEvent 계약)
        uid_mic, _ = gw._handle_transcript("컵 옮겨줘", source="mic_whisper")

        # (C) LLM 보조 정규화 개입 확인 (규칙 미매칭 발화 -> 표준 VoiceEvent)
        gw._llm_normalizer = _StubNormalizer()
        uid_llm, _ = gw._handle_transcript("아 목말라", source="mic_whisper")

        time.sleep(0.25)
        with lock:
            ev_cli = [e for e in received_events if e[0] == uid_cli]
            ev_mic = [e for e in received_events if e[0] == uid_mic]
            ev_llm = [e for e in received_events if e[0] == uid_llm]

        assert [(e[2], e[3], e[4], e[5]) for e in ev_cli] == [
            (KIND_OBJECT, True, "THIS", "cli_unit3"),
            (KIND_COMMAND, False, "HANDOVER", "cli_unit3"),
            (KIND_END, False, "END", "cli_unit3"),
        ]
        assert [(e[2], e[4], e[5]) for e in ev_mic] == [
            (KIND_OBJECT, "cup", "mic_whisper"),
            (KIND_COMMAND, "PLACE_AT", "mic_whisper"),
            (KIND_END, "END", "mic_whisper"),
        ]
        assert [(e[2], e[3], e[4], e[5]) for e in ev_llm] == [
            (KIND_OBJECT, True, "THIS", "mic_whisper_llm"),
            (KIND_COMMAND, False, "HANDOVER", "mic_whisper_llm"),
            (KIND_END, False, "END", "mic_whisper_llm"),
        ]

        ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
        ARTIFACT_PATH.write_text(
            json.dumps(
                {
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "cli_events": ev_cli,
                    "mic_events": ev_mic,
                    "llm_fallback_events": ev_llm,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    finally:
        if ex is not None:
            ex.shutdown()
        if spin_t is not None:
            spin_t.join(timeout=1.0)
        for n in (cli, gw):
            if n is not None:
                n.destroy_node()
        if rclpy.ok():
            rclpy.try_shutdown()
