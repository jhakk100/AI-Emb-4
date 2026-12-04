"""GPIO output drivers shared by authentication and the hardware tests."""

import math
import sys


DEFAULT_BUZZER_PWM_DUTY_CYCLE = 0.125
BUZZER_FREQUENCY_HZ = 2000
# Physical 40-pin header positions indexed by BCM GPIO number.
GPIO_HEADER = (27, 28, 3, 5, 7, 29, 31, 26, 24, 21, 19, 23, 32, 33,
               8, 10, 36, 11, 12, 35, 38, 40, 15, 16, 18, 22, 37, 13)


def gpio_supported():
    return sys.platform == 'linux'


def load_gpio():
    try:
        import gpiozero
    except ImportError as exc:
        raise RuntimeError('GPIO 패키지를 불러올 수 없습니다. '
                           'sudo apt install python3-gpiozero python3-lgpio') from exc
    return gpiozero


def read_buzzer_duty_cycle(settings):
    duty = settings.get('buzzer_pwm_duty_cycle', DEFAULT_BUZZER_PWM_DUTY_CYCLE)
    if type(duty) not in (int, float) or not math.isfinite(duty) or not 0 <= duty <= 0.5:
        raise ValueError('buzzer_pwm_duty_cycle은 0~0.5 사이 숫자여야 합니다.')
    return float(duty)


def read_pin(settings, key):
    pin = settings[key]
    if type(pin) is not int or not 0 <= pin <= 27:
        raise ValueError(f'{key}는 BCM GPIO 번호 0~27 정수여야 합니다.')
    return pin


def make_led(settings, gpio):
    pins = [read_pin(settings, key) for key in ('pin_led_red', 'pin_led_green', 'pin_led_blue')]
    if len(set(pins)) != len(pins):
        raise ValueError('RGB LED 핀 번호가 서로 겹칩니다.')
    active_high = settings['led_active_high']
    if type(active_high) is not bool:
        raise ValueError('led_active_high는 true 또는 false여야 합니다.')
    return gpio.RGBLED(*pins, active_high=active_high, pwm=False)


class PassiveBuzzer:
    def __init__(self, gpio, pin, duty_cycle):
        self.duty_cycle = duty_cycle
        self.output = gpio.PWMOutputDevice(pin, frequency=BUZZER_FREQUENCY_HZ, initial_value=0)

    def on(self):
        self.output.value = self.duty_cycle

    def off(self):
        self.output.off()

    def close(self):
        self.output.close()


def make_buzzer(settings, gpio):
    pin = read_pin(settings, 'pin_buzzer')
    buzzer_type = settings['buzzer_type']
    if buzzer_type == 'passive':
        return PassiveBuzzer(gpio, pin, read_buzzer_duty_cycle(settings))
    if buzzer_type == 'active':
        return gpio.Buzzer(pin)
    raise ValueError('buzzer_type은 active 또는 passive여야 합니다.')
