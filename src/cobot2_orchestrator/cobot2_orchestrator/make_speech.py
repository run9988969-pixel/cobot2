"""안내 문장을 AI 목소리(Supertonic 3) 소리 파일로 만들기. 문장을 바꿨을 때만 한 번 실행한다.

    ros2 run cobot2_orchestrator make_speech <모델 폴더> <소리 파일을 둘 폴더> [목소리]

목소리는 여자 F1~F5, 남자 M1~M5이고 정하지 않으면 F1이다. 이 컴퓨터 안에서 만든다. 모델: https://huggingface.co/Supertone/supertonic-3 (OpenRAIL-M. 사람을 흉내 내거나 AI 목소리인 것을 숨기지 말 것)
계산 순서는 https://github.com/supertone-inc/supertonic (MIT) 의 py/helper.py 를 따른다.
"""

from __future__ import annotations

import json
import sys
import wave
from pathlib import Path
from unicodedata import normalize

import numpy as np

from .gaze_dialog import ASK, SAY
from .speaker import file_name

NUMBERS = "일이삼사오육칠팔구"
SENTENCES = [*SAY.values(), ASK, *(f"{n}번, {ASK}" for n in range(1, 10))]
STEPS, SPEED = 12, 1.0


class Voice:
    def __init__(self, folder):
        import onnxruntime
        folder = Path(folder)
        option = onnxruntime.SessionOptions()
        option.intra_op_num_threads = 4
        self.duration, self.text, self.vector, self.vocoder = (
            onnxruntime.InferenceSession(str(folder / f"onnx/{name}.onnx"), option, providers=["CPUExecutionProvider"])
            for name in ("duration_predictor", "text_encoder", "vector_estimator", "vocoder"))
        config = json.loads((folder / "onnx/tts.json").read_text())
        self.index = json.loads((folder / "onnx/unicode_indexer.json").read_text())
        self.rate, factor = config["ae"]["sample_rate"], config["ttl"]["chunk_compress_factor"]
        self.part, self.width = config["ae"]["base_chunk_size"] * factor, config["ttl"]["latent_dim"] * factor
        self.folder = folder

    def make(self, text, voice, seed=0):
        """소리 배열 (-1 ~ 1)"""
        style = json.loads((self.folder / f"voice_styles/{voice}.json").read_text())
        ttl, dp = (np.array(style[k]["data"], np.float32).reshape(style[k]["dims"]) for k in ("style_ttl", "style_dp"))
        ids = np.array([[self.index[ord(c)] for c in f"<ko>{normalize('NFKD', text)}</ko>"]], np.int64)
        mask = np.ones((1, 1, ids.shape[1]), np.float32)
        seconds = self.duration.run(None, dict(text_ids=ids, style_dp=dp, text_mask=mask))[0] / SPEED
        meaning = self.text.run(None, dict(text_ids=ids, style_ttl=ttl, text_mask=mask))[0]
        length = int(np.ceil(seconds.max() * self.rate / self.part))
        x = np.random.default_rng(seed).standard_normal((1, self.width, length)).astype(np.float32)
        for step in range(STEPS):
            x = self.vector.run(None, dict(
                noisy_latent=x, text_emb=meaning, style_ttl=ttl, text_mask=mask, latent_mask=np.ones((1, 1, length), np.float32),
                current_step=np.array([step], np.float32), total_step=np.array([STEPS], np.float32)))[0]
        return self.vocoder.run(None, dict(latent=x))[0].ravel()[:int(seconds.max() * self.rate)]


def save(path, sound, rate):
    path.parent.mkdir(parents=True, exist_ok=True)
    sound = sound / max(np.abs(sound).max(), 1e-6) * 0.7        # 문장마다 크기를 비슷하게
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes((sound * 32767).astype("<i2").tobytes())


def spoken(text):
    """"3번" 을 "삼 번" 으로 읽게"""
    return f"{NUMBERS[int(text[0]) - 1]} {text[1:]}" if text[0].isdigit() else text


def main():
    if len(sys.argv) not in (3, 4):
        raise SystemExit("사용법: make_speech <모델 폴더> <소리 파일을 둘 폴더> [목소리]")
    model, folder, name = *map(Path, sys.argv[1:3]), (sys.argv[3:] or ["F1"])[0]
    voice = Voice(model.expanduser())
    for text in SENTENCES:
        save(folder.expanduser() / file_name(text), voice.make(spoken(text), name), voice.rate)
    print(f"{name}: {len(SENTENCES)}개")


if __name__ == "__main__":
    main()
