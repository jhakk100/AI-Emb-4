"""카메라 없이 RGB LED 또는 부저의 GPIO 출력만 점검합니다."""

import argparse
from contextlib import contextmanager
from functools import partial
import json
from pathlib import Path
import sys
from time import sleep


SETTINGS_PATH = Path(__file__).with_name('set5.json')
LED_COLORS = (
    ('빨강', 'pin_led_red', (1, 0, 0)),
    ('초록', 'pin_led_green', (0, 1, 0)),
    ('파랑', 'pin_led_blue', (0, 0, 1)),
)


def read_pin(settings, key):
    pin = settings[key]
    if type(pin) is not int or not 0 <= pin <= 27:
        raise ValueError(f'{key}는 BCM GPIO 번호 0~27 정수여야 합니다.')
    return pin


def load_gpio():
    try:
        import gpiozero
    except ImportError as exc:
        raise RuntimeError('GPIO 패키지를 불러올 수 없습니다. '
                           'sudo apt install python3-gpiozero python3-lgpio') from exc
    return gpiozero


def load_settings():
    settings = json.loads(SETTINGS_PATH.read_text(encoding='utf-8-sig'))
    if not isinstance(settings, dict):
        raise ValueError('set5.json은 JSON 객체여야 합니다.')
    return settings


@contextmanager
def led_output(settings, gpio):
    pins = [read_pin(settings, key) for _, key, _ in LED_COLORS]
    if len(set(pins)) != len(pins):
        raise ValueError('RGB LED 핀 번호가 서로 겹칩니다.')
    active_high = settings['led_active_high']
    if type(active_high) is not bool:
        raise ValueError('led_active_high는 true 또는 false여야 합니다.')

    with gpio.RGBLED(*pins, active_high=active_high, pwm=False) as led:
        try:
            yield led
        finally:
            led.off()


@contextmanager
def buzzer_output(settings, gpio):
    pin = read_pin(settings, 'pin_buzzer')
    buzzer_type = settings['buzzer_type']
    if buzzer_type not in ('active', 'passive'):
        raise ValueError('buzzer_type은 active 또는 passive여야 합니다.')

    passive = buzzer_type == 'passive'
    device = gpio.TonalBuzzer(pin, mid_tone=2000.0) if passive else gpio.Buzzer(pin)
    with device as buzzer:
        play = partial(buzzer.play, buzzer.mid_tone) if passive else buzzer.on
        stop = buzzer.stop if passive else buzzer.off
        try:
            yield play, stop
        finally:
            stop()


def test_led(settings, gpio):
    with led_output(settings, gpio) as led:
        for name, key, color in LED_COLORS:
            print(f'{name} 켜짐 (BCM GPIO{settings[key]})', flush=True)
            led.color = color
            sleep(1)
            led.off()
            sleep(0.2)


def test_buzzer(settings, gpio):
    with buzzer_output(settings, gpio) as (play, stop):
        print(f'부저 2회 울림 (BCM GPIO{settings["pin_buzzer"]}, {settings["buzzer_type"]})', flush=True)
        for _ in range(2):
            play()
            sleep(0.25)
            stop()
            sleep(0.25)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('device', choices=('led', 'buzzer'), help='점검할 장치')
    args = parser.parse_args(argv)

    try:
        gpio = load_gpio()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1

    try:
        settings = load_settings()
        check = test_led if args.device == 'led' else test_buzzer
        check(settings, gpio)
    except KeyboardInterrupt:
        print('\n테스트를 중단했습니다.')
        return 130
    except (OSError, RuntimeError, ValueError, KeyError, gpio.exc.GPIOZeroError) as exc:
        print(f'GPIO 테스트 오류. 핀 설정과 GPIO 사용 상태를 확인하세요. ({exc})', file=sys.stderr)
        return 1

    print('테스트 동작이 끝났습니다. 실제 LED 색상 또는 부저 소리를 확인하세요.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
