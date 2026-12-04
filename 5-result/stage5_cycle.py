"""앱의 인증 결과와 5단계 출입 처리, GPIO 출력을 연결한다.

인증 시도가 생기면 5-result.py의 ResultHandler.handle()을 별도 스레드에서 실행하고(문 열림 3초·버튼 대기
동안 화면이 멈추지 않게), 화면은 phase / led_state() / advance()로 진행 상황을 읽는다.
LED·버튼은 실제 GPIO 장치가 있으면 같이 쓰고, 없으면(노트북) 화면 LED·화면 버튼으로만 동작한다.
"""

from contextlib import ExitStack
import importlib.util
from pathlib import Path
import sys
import threading
import time

from gpio_outputs import gpio_supported


OFF = (0, 0, 0)


def load_stage5():
    if 'stage5_result' in sys.modules:
        return sys.modules['stage5_result']
    path = Path(__file__).with_name('5-result.py')
    spec = importlib.util.spec_from_file_location('stage5_result', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules['stage5_result'] = module
    spec.loader.exec_module(module)
    return module


stage5 = load_stage5()


class VirtualLED:
    """5단계가 켜는 LED 색을 기억해 화면에 표시. 실제 RGBLED가 있으면 같은 명령을 그대로 전달."""
    def __init__(self, real=None):
        self.real = real
        self._lock = threading.Lock()
        self._state = ('off', None)
        self._blink_timing = None

    @property
    def color(self):
        return self.describe()[0]

    @color.setter
    def color(self, value):
        with self._lock:
            if self.real is not None:
                self.real.color = value
            self._state = ('solid', tuple(float(v) for v in value))
            self._blink_timing = None

    def off(self):
        with self._lock:
            if self.real is not None:
                self.real.off()
            self._state = ('off', None)
            self._blink_timing = None

    def blink(self, on_time=1, off_time=1, on_color=(1, 1, 1), off_color=(0, 0, 0), background=True, **_):
        with self._lock:
            if self.real is not None:
                self.real.blink(on_time=on_time, off_time=off_time, on_color=on_color,
                                off_color=off_color, background=background)
            self._state = ('blink', tuple(on_color))
            self._blink_timing = (time.monotonic(), on_time, off_time, tuple(off_color))

    def output_color(self):
        with self._lock:
            if self.real is not None:
                return tuple(self.real.value)
            kind, color = self._state
            if kind == 'off':
                return OFF
            if self._blink_timing is not None:
                started, on_time, off_time, off_color = self._blink_timing
                if (time.monotonic()-started) % (on_time+off_time) >= on_time:
                    return off_color
            return color

    def describe(self):
        """(RGB 0~1, 이름) - 이름: off / green / red / red_blink / other"""
        with self._lock:
            kind, value = self._state
        if kind == 'off':
            return (0, 0, 0), 'off'
        key = tuple(round(v) for v in value)
        if kind == 'blink':
            return value, 'red_blink' if key == (1, 0, 0) else 'other'
        return value, {(0, 1, 0): 'green', (1, 0, 0): 'red'}.get(key, 'other')

    def close(self):
        if self.real is not None:
            self.real.close()


class PanelButton:
    """화면의 '수동 개방 버튼'. 실제 버튼이 있으면 둘 중 어느 쪽을 눌러도 같은 처리."""
    def __init__(self, real=None):
        self.real = real
        self._callback = None

    @property
    def when_pressed(self):
        return self._callback

    @when_pressed.setter
    def when_pressed(self, callback):
        self._callback = callback
        if self.real is not None:
            self.real.when_pressed = callback

    @property
    def waiting(self):
        return self._callback is not None

    def press(self):
        callback = self._callback
        if callback is None:      # 5단계 수동 처리 대기 중이 아니면 무시(문이 열리지 않음)
            return False
        callback()
        return True

    def close(self):
        self._callback = None
        if self.real is not None:
            self.real.close()


class Stage5Cycle:
    """DoorCycle과 같은 사용법(phase / completed / mode / reset / advance)에 5단계 처리를 연결."""
    def __init__(self, mode='continuous', use_gpio=True, enable_voice=None):
        settings = dict(stage5.SET5)
        if enable_voice is not None:
            settings['enable_voice'] = enable_voice
        self.led, self.button = VirtualLED(), PanelButton()
        self.handler = stage5.ResultHandler(self.led, button=self.button, settings=settings)
        self.settings = settings
        self.mode = mode
        self.last_action = None
        self.last_result = None
        self._worker = None
        self._outcome = {}
        self.manual_started = None
        self._suspended = False
        self._status_output = None
        self.gpio_available = use_gpio and gpio_supported()
        self.gpio_error = None
        self.reset()
        if self.gpio_available:
            self.set_gpio(True)

    @property
    def gpio_connected(self):
        return self.led.real is not None

    def set_gpio(self, enabled):
        if not self.gpio_available or self.phase != 'waiting' or self.processing or self._suspended:
            return False
        self.gpio_error = None
        if enabled == self.gpio_connected:
            return True
        try:
            if enabled:
                led, buzzer, button = stage5.make_devices(self.settings)
                self.led.real, self.handler.buzzer, self.button.real = led, buzzer, button
            else:
                devices = (self.led.real, self.handler.buzzer, self.button.real)
                self.led.real = self.handler.buzzer = self.button.real = None
                with ExitStack() as cleanup:
                    for device in devices:
                        if device is not None:
                            cleanup.callback(device.close)
        except Exception as exc:
            self.gpio_error = str(exc)
            return False
        finally:
            self._status_output = None
        return True

    def show_status_led(self, rgb, blink=False):
        if self.phase != 'waiting' or self._status_output == (rgb, blink):
            return
        if blink:
            self.led.blink(on_time=.5, off_time=.5, on_color=rgb)
        elif rgb == OFF:
            self.led.off()
        else:
            self.led.color = rgb
        self._status_output = (rgb, blink)

    def output_color(self):
        return self.led.output_color()

    def start_gpio_test(self, rgb):
        if self.phase != 'waiting' or self.processing or self._suspended:
            return False
        self._status_output = None
        if rgb is not None:
            self.led.color = rgb
        elif self.handler.buzzer is not None:
            self.handler.buzzer.on()
        return True

    def finish_gpio_test(self):
        try:
            if self.handler.buzzer is not None:
                self.handler.buzzer.off()
        finally:
            self.led.off()
            self._status_output = None

    def reset(self):
        if self.processing or self._suspended:
            return False
        self.phase = 'waiting'
        self.completed = False
        return True

    @property
    def processing(self):
        return self._worker is not None and self._worker.is_alive()

    def start(self, now, name, score, frame=None, auth_ms=None, message=""):
        """4단계 결과 (이름, 점수)로 5단계 시작. 이미 처리 중이면 False."""
        if self._suspended or self.phase != 'waiting' or self.completed or (self._worker and self._worker.is_alive()):
            return False
        auth = stage5.from_stage4((name, score), frame=frame, auth_ms=auth_ms)
        auth.message = message
        self.last_result = auth
        self._outcome = {}
        self.manual_started = None

        def work():
            try:
                self._outcome['action'] = self.handler.handle(auth)
            except BaseException as exc:  # 5단계 오류도 화면에 전달
                self._outcome['error'] = exc

        self.phase = 'processing'
        self._status_output = None
        self._worker = threading.Thread(target=work, daemon=True)
        self._worker.start()
        return True

    def led_state(self):
        """처리 중 화면 표시용: (LED 색 이름, 깜빡임 여부, 문구)"""
        _, name = self.led.describe()
        if name == 'green':
            return 'green', False, '문이 열렸습니다.'
        if name == 'red':
            return 'red', False, f'인증 실패 ({self.handler.fail_count}/{self.settings["max_retries"]})'
        if name == 'red_blink':
            if self.manual_started is None:
                self.manual_started = time.monotonic()
            left = max(0, self.settings['manual_timeout'] - (time.monotonic() - self.manual_started))
            return 'red', True, f'3회 실패 · 수동 개방 버튼 대기 {left:.0f}초'
        return 'yellow', False, '결과 처리 중'

    def advance(self, now):
        """처리가 끝났으면 'retry' / 'reset' / 'finished' 중 하나, 아직이면 None."""
        if self._suspended or self.phase != 'processing' or (self._worker and self._worker.is_alive()):
            return None
        self.phase = 'waiting'
        if 'error' in self._outcome:
            raise RuntimeError(f'5단계 처리 오류: {self._outcome["error"]}')
        self.last_action = self._outcome.get('action')
        if self.last_action == stage5.Action.RETRY:
            return 'retry'
        self.handler.reset_session()
        self.completed = self.mode == 'once'
        return 'finished' if self.completed else 'reset'

    def press_manual(self):
        if self._suspended:
            return False
        return self.button.press()

    def suspend(self):
        if self.phase != 'waiting' or self.processing:
            return False
        self._suspended = True
        return True

    def resume(self):
        self._suspended = False

    def close(self):
        self.cancel()
        if self._worker is not None:
            self._worker.join()
        self.handler.close()

    def cancel(self):
        self.handler.cancel_event.set()
