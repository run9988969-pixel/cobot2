"""호출어 모듈. "hello rokey" 를 감지한다."""
import logging

import openwakeword.utils
from openwakeword.model import Model

from voice_processing.settings import WAKEUP_MODEL, WAKEUP_THRESHOLD, resource_path

log = logging.getLogger("voice.wakeup")


class WakeupWord:
    def __init__(self):
        openwakeword.utils.download_models()
        self.model = Model(wakeword_models=[resource_path(WAKEUP_MODEL)])
        self.model_name = WAKEUP_MODEL.split(".", maxsplit=1)[0]

    def is_wakeup(self, frame):
        confidence = float(self.model.predict(frame)[self.model_name])
        if confidence > 0.1:
            log.debug("호출어 점수 %.2f (기준 %.2f)", confidence, WAKEUP_THRESHOLD)
        return confidence > WAKEUP_THRESHOLD

    def reset(self):
        """앞에서 들은 소리를 잊는다. 같은 호출어를 두 번 감지하지 않게 한다."""
        self.model.reset()
