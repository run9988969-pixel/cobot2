"""Headless ROS 2 voice gateway node.

Parsing lives *inside* this node (`voice_parser.py`). Both live/topic text inputs
and the optional CLI injection service (`/voice/submit_utterance`) feed the exact
same internal parse-and-publish path, emitting ordered `cobot2_msgs/VoiceEvent`
messages on `/voice/events`.

`gaze_dialog:=true` adds the spoken gaze dialog ("로키" → "이 물체가 맞나요?" → "맞아"):
sentences go to the dialog first, and a command said there reaches `/voice/events`
only after the user has confirmed the thing in `cobot2_gaze`.

`/cobot2/voice_status` and `/cobot2/voice_sentence` only feed the voice window (`cobot2_hmi`).
"""

from __future__ import annotations

from dataclasses import replace
import logging
import threading
import time
from typing import List, Optional

import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import SetBool

from cobot2_msgs.msg import GazeRequest, GazeStatus, OrchestratorState, VoiceEvent, VoiceSentence, VoiceStatus
from cobot2_msgs.srv import SubmitUtterance

from .boundary_adapters import parse_legacy_voice_keyword_json
from .dialog_listener import DialogListener, Ears
from .gaze_dialog import GazeDialog
from .gaze_words import to_team
from .speaker import Speaker
from .voice_display import VoiceDisplay
from .voice_audio import (
    LlmNormalizer,
    MicCaptureWorker,
    OpenAILlmNormalizer,
    UtteranceSegment,
    VoiceAudioConfig,
    create_default_transcriber,
)
from .voice_parser import KIND_COMMAND, ParsedVoiceEvent, parse_utterance


class _LogBridge(logging.Handler):
    """순수 Python 모듈(시선 대화, 듣기)의 로그를 이 노드의 로그로 보냅니다."""

    def __init__(self, logger) -> None:
        super().__init__(logging.INFO)
        self._logger = logger

    def emit(self, record: logging.LogRecord) -> None:
        text = record.getMessage()
        if record.levelno >= logging.WARNING:
            self._logger.warning(text)
        else:
            self._logger.info(text)


class VoiceGatewayNode(Node):
    """Decoupled headless voice event publisher + CLI input port."""

    def __init__(self) -> None:
        super().__init__("voice_gateway_node")

        self.declare_parameter("events_topic", "/voice/events")
        self.declare_parameter("text_input_topic", "/voice/text_input")
        self.declare_parameter("submit_service", "/voice/submit_utterance")
        self.declare_parameter("bridge_legacy_keyword_topic", True)
        self.declare_parameter("legacy_keyword_topic", "/voice/keyword")

        # 선택적 마이크 캡처·STT 설정 (기본 비활성: 마이크·API 키 없이 CLI/토픽 경로 100% 유지)
        self.declare_parameter("enable_mic", False)
        self.declare_parameter("mic_sample_rate_hz", 16000)
        self.declare_parameter("mic_rms_threshold", 0.015)
        self.declare_parameter("mic_end_silence_s", 0.70)
        self.declare_parameter("mic_min_speech_s", 0.35)
        self.declare_parameter("mic_max_utterance_s", 8.0)
        self.declare_parameter("mic_device", "")
        self.declare_parameter("stt_backend", "openai_whisper")
        self.declare_parameter("stt_model", "whisper-1")
        self.declare_parameter("stt_language", "ko")
        self.declare_parameter("stt_api_key_env", "OPENAI_API_KEY")
        self.declare_parameter("enable_llm_fallback", False)
        self.declare_parameter("llm_model", "gpt-4o-mini")

        # 시선 대화 (기본 꺼짐). LOOK 요청을 받은 시선 프로그램은 실제 로봇을 움직일 수 있다
        self.declare_parameter("gaze_dialog", False)
        self.declare_parameter("gaze_request_topic", "/cobot2/gaze_request")
        self.declare_parameter("gaze_status_topic", "/cobot2/gaze_status")
        self.declare_parameter("wake_word_model", "")
        self.declare_parameter("live_text_model", "")
        self.declare_parameter("speech_dir", "")
        self.declare_parameter("mic_near_peak", 4500)

        events_topic = str(self.get_parameter("events_topic").value)
        text_topic = str(self.get_parameter("text_input_topic").value)
        submit_srv_name = str(self.get_parameter("submit_service").value)
        bridge_legacy = bool(self.get_parameter("bridge_legacy_keyword_topic").value)
        legacy_kw_topic = str(self.get_parameter("legacy_keyword_topic").value)

        self._lock = threading.Lock()
        self._utterance_seq: int = 0
        self._mic_worker: Optional[MicCaptureWorker] = None
        self._llm_normalizer: Optional[LlmNormalizer] = None
        self._dialog: Optional[GazeDialog] = None
        self._listener: Optional[DialogListener] = None

        self._cb_in = MutuallyExclusiveCallbackGroup()
        self._cb_srv = MutuallyExclusiveCallbackGroup()

        self._pub_events = self.create_publisher(VoiceEvent, events_topic, 30)
        # 음성 창에 보여 줄 것과 창의 말하기/멈추기 버튼
        self._pub_status = self.create_publisher(VoiceStatus, "/cobot2/voice_status", 10)
        self._pub_sentence = self.create_publisher(VoiceSentence, "/cobot2/voice_sentence", 30)
        self._display = VoiceDisplay(self._send_status, self._send_sentence, lambda: self._pub_status.get_subscription_count() > 0)
        self.create_service(SetBool, "/cobot2/voice_listen", self._srv_listen, callback_group=self._cb_srv)
        self.create_timer(1.0, self._display.send)
        self.create_subscription(String, text_topic, self._on_text_input, 10, callback_group=self._cb_in)
        self.create_service(
            SubmitUtterance, submit_srv_name, self._srv_submit_utterance, callback_group=self._cb_srv
        )
        if bridge_legacy:
            self.create_subscription(
                String, legacy_kw_topic, self._on_legacy_keyword, 10, callback_group=self._cb_in
            )

        self._init_optional_llm_fallback()
        if bool(self.get_parameter("gaze_dialog").value):
            self._init_gaze_dialog()
        self._init_optional_mic()

        self.get_logger().info(
            f"VoiceGatewayNode ready | out={events_topic} | cli_srv={submit_srv_name} "
            f"| text_in={text_topic} | legacy_kw={legacy_kw_topic if bridge_legacy else 'OFF'} "
            f"| mic={'ON' if self._mic_worker is not None or self._listener is not None else 'OFF'} "
            f"| gaze_dialog={'ON' if self._dialog is not None else 'OFF'} "
            f"| llm_fallback={'ON' if self._llm_normalizer is not None else 'OFF'}"
        )

    def _init_optional_llm_fallback(self) -> None:
        if not bool(self.get_parameter("enable_llm_fallback").value):
            return
        llm_model = str(self.get_parameter("llm_model").value)
        api_key_env = str(self.get_parameter("stt_api_key_env").value)
        try:
            self._llm_normalizer = OpenAILlmNormalizer(model=llm_model, api_key_env=api_key_env)
        except Exception as exc:
            self.get_logger().warning(f"LLM 보조 정규화 비활성화(사유: {exc})")
            self._llm_normalizer = None

    def _init_gaze_dialog(self) -> None:
        self._log_bridge = _LogBridge(self.get_logger())
        voice_log = logging.getLogger("cobot2.voice")
        voice_log.setLevel(logging.INFO)
        voice_log.addHandler(self._log_bridge)
        self._pub_gaze = self.create_publisher(GazeRequest, str(self.get_parameter("gaze_request_topic").value), 10)
        self._speaker = Speaker(str(self.get_parameter("speech_dir").value))
        self._dialog = GazeDialog(
            self._send_gaze_request,
            self._speaker.say,
            lambda text: self._publish_command(text, source="gaze_dialog"),
            lambda: self._listener.wake() if self._listener is not None else None,
            launch=self._ask_for_gaze_window,
        )
        self.create_subscription(
            GazeStatus, str(self.get_parameter("gaze_status_topic").value), self._on_gaze_status, 10, callback_group=self._cb_in
        )
        self.create_subscription(
            OrchestratorState, "/cobot2/orchestrator_state", self._on_task_state, 20, callback_group=self._cb_in
        )
        self._dialog.start()

    def _on_gaze_status(self, msg: GazeStatus) -> None:
        self._dialog.on_status(
            {k: getattr(msg, k) for k in ("stage", "number", "count", "problem", "note", "result_id", "result")}
        )

    def _on_task_state(self, msg: OrchestratorState) -> None:
        self._dialog.on_task(
            {
                "state": msg.state,
                "holding": bool(msg.holding_object),
                "action": msg.last_action,
                "error": msg.last_error_code,
                "utterance": int(msg.active_utterance_id),
            }
        )

    def _send_gaze_request(self, action: str, number: int = 0, direction: str = "", heard: Optional[float] = None) -> None:
        heard = time.time() if heard is None else heard
        msg = GazeRequest(action=getattr(GazeRequest, action), number=int(number), direction=direction)
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.heard.sec, msg.heard.nanosec = int(heard), int(heard % 1 * 1e9)
        self._pub_gaze.publish(msg)
        self.get_logger().info(f"시선 요청: {action} {direction or number or ''}")

    def _ask_for_gaze_window(self) -> bool:
        """꺼진 시선 화면을 켜 달라고 합니다. 들어 줄 캘리브레이션 창이 없으면 False를 돌려줍니다."""
        if not self._pub_gaze.get_subscription_count():
            return False
        self._send_gaze_request("OPEN")
        return True

    def _send_status(self, d: dict) -> None:
        msg = VoiceStatus(**d, question=self._dialog.question if self._dialog is not None else "")
        msg.header.stamp = self.get_clock().now().to_msg()
        self._pub_status.publish(msg)

    def _send_sentence(self, d: dict) -> None:
        receivers = self._pub_events.get_subscription_count()
        if d["status"] == "sent" and not receivers:
            d["status"] = "no_receiver"
        stamp = self.get_clock().now().to_msg()
        msg = VoiceSentence(**{**d, "events": [self._to_msg(ev, stamp) for ev in d["events"]]}, receivers=receivers)
        msg.header.stamp = stamp
        self._pub_sentence.publish(msg)

    def _show_sentence(self, text: str, source: str, events: List[ParsedVoiceEvent]) -> None:
        useful = any(ev.canonical != "END" for ev in events)
        self._display.sentence(None, text, source, "sent" if useful else "no_command", events)

    def _srv_listen(self, req: SetBool.Request, res: SetBool.Response) -> SetBool.Response:
        """음성 창의 말하기(True), 멈추기(False) 버튼."""
        res.success = self._listener is not None
        if self._listener is None:
            res.message = "시선 대화로 듣는 중이 아닙니다 (gaze_dialog, enable_mic)"
        elif req.data:
            self._listener.wake()
        else:
            self._listener.finish()
        return res

    def _publish_command(self, text: str, source: str) -> bool:
        """명령을 이벤트로 내보냅니다. 받는 노드가 없으면 보내지 않고 False를 돌려줍니다."""
        if not self._pub_events.get_subscription_count():
            self._display.sentence(None, text, source, "no_receiver")
            return False
        _, events = self._process_text(text, source=source)
        return any(ev.kind == KIND_COMMAND for ev in events)

    def _forward_from_mic(self, text: str) -> List[ParsedVoiceEvent]:
        """시선 대화가 아닌 말. 해석기가 "멈춰줘"의 "줘"도 명령으로 보므로 확실한 명령만 넘깁니다."""
        if to_team(text):
            return self._handle_transcript(text, source="mic_whisper")[1]
        self.get_logger().info(f"명령이 아니라 넘기지 않음: '{text}'")
        return []

    def _dialog_took(self, text: str) -> bool:
        """글로 들어온 문장(CLI, 토픽)을 시선 대화가 받았는지. 마이크 없이도 같은 길로 시험할 수 있습니다."""
        took = self._dialog is not None and self._dialog.sentence(text, time.time(), text)
        if took:
            self._display.sentence(None, text, "text", "gaze")
        return took

    def _init_optional_mic(self) -> None:
        if not bool(self.get_parameter("enable_mic").value):
            return
        cfg = VoiceAudioConfig(
            sample_rate_hz=int(self.get_parameter("mic_sample_rate_hz").value),
            rms_speech_threshold=float(self.get_parameter("mic_rms_threshold").value),
            end_silence_s=float(self.get_parameter("mic_end_silence_s").value),
            min_speech_s=float(self.get_parameter("mic_min_speech_s").value),
            max_utterance_s=float(self.get_parameter("mic_max_utterance_s").value),
            stt_model=str(self.get_parameter("stt_model").value),
            stt_language=str(self.get_parameter("stt_language").value),
            api_key_env=str(self.get_parameter("stt_api_key_env").value),
            device=str(self.get_parameter("mic_device").value).strip() or None,
        )
        backend = str(self.get_parameter("stt_backend").value)
        try:
            if self._dialog is not None:
                # 짧은 말이 많아 예시 문장을 주면 Whisper가 그 말로 지어내므로 주지 않는다
                transcriber = create_default_transcriber(backend, replace(cfg, stt_prompt="", timeout_s=30.0))
                wake, live = (str(self.get_parameter(n).value) for n in ("wake_word_model", "live_text_model"))
                self._listener = DialogListener(
                    lambda: Ears(wake, live, cfg.device or ""),
                    self._dialog,
                    transcriber.transcribe,
                    self._forward_from_mic,
                    self._speaker.talking,
                    near_peak=int(self.get_parameter("mic_near_peak").value),
                    show=self._display,
                )
                self._listener.start()
                return
            transcriber = create_default_transcriber(backend, cfg)
            worker = MicCaptureWorker(
                cfg,
                transcriber,
                on_transcript=self._on_mic_transcript,
                on_error=lambda msg: self.get_logger().warning(f"[mic] {msg}"),
            )
            worker.start(open_mic_device=True)
            self._mic_worker = worker
        except Exception as exc:
            self.get_logger().warning(
                f"마이크 STT 비활성화(CLI /voice/submit_utterance 경로는 정상 유지). 사유: {exc}"
            )
            self._mic_worker = None

    def _on_mic_transcript(self, text: str, seg: UtteranceSegment) -> None:
        self.get_logger().info(
            f"[mic] 전사 수신 ({seg.duration_s:.2f}s, peak_rms={seg.peak_rms:.3f}): '{text}'"
        )
        _, events = self._handle_transcript(text, source="mic_whisper")
        self._show_sentence(text, "mic", events)

    def _handle_transcript(self, text: str, source: str) -> tuple[int, List[ParsedVoiceEvent]]:
        """전사된 문장을 규칙 파서로 우선 처리하고, 명령 미매칭·옵션 활성 시에만 LLM 정규화를 거칩니다."""
        raw = str(text or "").strip()
        if not raw:
            return 0, []
        uid = self._next_utterance_id()
        events = parse_utterance(raw, utterance_id=uid, source=source)
        has_cmd = any(ev.kind == KIND_COMMAND for ev in events)
        if (not has_cmd) and self._llm_normalizer is not None:
            try:
                normalized = str(self._llm_normalizer.normalize(raw) or "").strip()
            except Exception as exc:
                self.get_logger().warning(f"LLM 보조 정규화 호출 실패: {type(exc).__name__}: {exc}")
                normalized = ""
            if normalized:
                norm_events = parse_utterance(normalized, utterance_id=uid, source=f"{source}_llm")
                if any(ev.kind == KIND_COMMAND for ev in norm_events):
                    self.get_logger().info(f"[utt#{uid}] LLM 보조 정규화 적용: '{raw}' -> '{normalized}'")
                    events = norm_events
        if events:
            self._emit_events(events)
            summary = " -> ".join(ev.short_label() for ev in events)
            self.get_logger().info(f"[utt#{uid} src={source}] '{raw}' => {summary}")
        return uid, events

    def destroy_node(self) -> bool:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
        if self._dialog is not None:
            logging.getLogger("cobot2.voice").removeHandler(self._log_bridge)
        if self._mic_worker is not None:
            self._mic_worker.stop()
            self._mic_worker = None
        return super().destroy_node()

    def _next_utterance_id(self) -> int:
        with self._lock:
            self._utterance_seq += 1
            return self._utterance_seq

    def _emit_events(self, events: List[ParsedVoiceEvent]) -> None:
        stamp = self.get_clock().now().to_msg()
        for ev in events:
            self._pub_events.publish(self._to_msg(ev, stamp))

    @staticmethod
    def _to_msg(ev: ParsedVoiceEvent, stamp) -> VoiceEvent:
        msg = VoiceEvent()
        msg.header.stamp = stamp
        msg.header.frame_id = ""
        msg.utterance_id = int(ev.utterance_id)
        msg.seq = int(ev.seq)
        msg.kind = int(ev.kind)
        msg.is_deictic = bool(ev.is_deictic)
        msg.role = str(ev.role)
        msg.canonical = str(ev.canonical)
        msg.raw_text = str(ev.raw_text)
        msg.source = str(ev.source)
        return msg

    def _process_text(self, text: str, source: str) -> tuple[int, List[ParsedVoiceEvent]]:
        uid = self._next_utterance_id()
        events = parse_utterance(text, utterance_id=uid, source=source)
        if events:
            self._emit_events(events)
            summary = " -> ".join(ev.short_label() for ev in events)
            self.get_logger().info(f"[utt#{uid} src={source}] '{text}' => {summary}")
        self._show_sentence(text, source, events)
        return uid, events

    def _on_text_input(self, msg: String) -> None:
        text = str(msg.data or "").strip()
        if not text or self._dialog_took(text):
            return
        self._process_text(text, source="text_topic")

    def _on_legacy_keyword(self, msg: String) -> None:
        uid = self._next_utterance_id()
        events, err = parse_legacy_voice_keyword_json(msg.data, utterance_id=uid)
        if err:
            self.get_logger().warning(f"Ignored invalid legacy /voice/keyword payload: {err}")
            return
        if events:
            self._emit_events(events)
            self.get_logger().info(
                f"[utt#{uid} src=legacy_voice] => {' -> '.join(ev.short_label() for ev in events)}"
            )

    def _srv_submit_utterance(
        self, req: SubmitUtterance.Request, res: SubmitUtterance.Response
    ) -> SubmitUtterance.Response:
        text = str(req.text or "").strip()
        if not text:
            res.accepted = False
            res.utterance_id = 0
            res.event_count = 0
            res.summary = ""
            res.message = "Empty utterance text."
            return res

        if self._dialog_took(text):
            res.accepted = True
            res.message = "Taken by the gaze dialog; a command is published after the user confirms the thing."
            return res

        source = str(req.source or "").strip() or "cli_service"
        uid, events = self._process_text(text, source=source)
        res.accepted = bool(events)
        res.utterance_id = int(uid)
        res.event_count = len(events)
        res.summary = " -> ".join(ev.short_label() for ev in events)
        res.message = "Parsed and published on /voice/events." if events else "No events parsed."
        return res


def main(args=None) -> None:
    rclpy.init(args=args)
    node = VoiceGatewayNode()
    ex = MultiThreadedExecutor(num_threads=2)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        ex.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
