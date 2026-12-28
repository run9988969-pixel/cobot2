"""마이크 모듈. 장치를 고르고 소리를 읽는다."""
import os

import sounddevice as sd

from voice_processing.settings import FRAME, SAMPLE_RATE


def resolve_input_device():
    """VOICE_MIC_DEVICE, 16kHz 마이크, 시스템 기본 장치(None) 순서로 고른다."""
    override = os.environ.get("VOICE_MIC_DEVICE")
    if override:
        return int(override) if override.isdigit() else override
    for idx, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0 and int(round(dev["default_samplerate"])) == SAMPLE_RATE:
            return idx
    return None


class Microphone:
    def __init__(self):
        self.stream = None
        self.name = ""

    def open(self):
        device = resolve_input_device()
        self.name = sd.query_devices(device, "input")["name"]
        self.stream = sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="int16", blocksize=FRAME, device=device)
        self.stream.start()

    def read(self):
        """0.08초 분량의 소리와, 그 사이 놓친 소리가 있었는지를 돌려준다."""
        audio, overflowed = self.stream.read(FRAME)
        return audio.flatten(), overflowed

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None


if __name__ == "__main__":
    chosen = resolve_input_device()
    print("선택된 장치:", "시스템 기본값" if chosen is None else chosen)
    for idx, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            print(f"  [{idx}] {d['name']} @ {int(round(d['default_samplerate']))}Hz")
