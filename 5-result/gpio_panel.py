"""Wiring and output controls inside the application options."""

from functools import partial
import tkinter as tk
from tkinter import ttk

from gpio_outputs import GPIO_HEADER


class GpioPanel(ttk.Frame):
    def __init__(self, parent, settings, connect, test):
        super().__init__(parent, padding=12)
        self.connection = tk.StringVar(master=self)
        self.feedback = tk.StringVar(master=self)
        self.controls = None
        ttk.Label(self, textvariable=self.connection).pack(anchor='w')
        self.connection_button = ttk.Button(self, command=connect)
        self.connection_button.pack(anchor='w', pady=(5, 12))

        wiring = ttk.Frame(self)
        wiring.pack(fill='x')
        for row, (label, key) in enumerate((('LED 빨강', 'pin_led_red'), ('LED 초록', 'pin_led_green'),
                                            ('LED 파랑', 'pin_led_blue'), ('부저 신호', 'pin_buzzer'),
                                            ('수동 버튼', 'pin_button'))):
            bcm = settings[key]
            ttk.Label(wiring, text=label).grid(row=row, column=0, sticky='w', padx=(0, 16), pady=2)
            ttk.Label(wiring, text=f'{GPIO_HEADER[bcm]}번 핀 · BCM {bcm}').grid(row=row, column=1, sticky='w')
        common = 'GND 14번' if settings['led_active_high'] else '3.3V 1번'
        ttk.Label(self, text=f'LED 공통 {common} · 부저 VCC 3.3V 17번 / GND 20번', wraplength=350).pack(
            anchor='w', pady=(6, 12))

        buttons = ttk.Frame(self)
        buttons.pack(fill='x')
        outputs = (('R', (1, 0, 0)), ('G', (0, 1, 0)), ('B', (0, 0, 1)), ('부저', None))
        self.test_buttons = []
        for column, (caption, rgb) in enumerate(outputs):
            button = ttk.Button(buttons, text=caption, command=partial(test, caption, rgb), width=6)
            button.grid(row=0, column=column, sticky='ew', padx=(0, 4))
            buttons.columnconfigure(column, weight=1)
            self.test_buttons.append(button)
        ttk.Label(self, textvariable=self.feedback, wraplength=350).pack(anchor='w', pady=(8, 0))
        ttk.Label(self, text='흰색 대기 · 노랑 조건 확인 · 파랑 저장\n초록 개방 · 빨강 실패 · 보라 등록\n빨강 점멸 수동 개방 대기',
                  wraplength=350).pack(anchor='w', pady=(8, 0))

    def refresh(self, available, connected, busy, testing, error):
        current = (available, connected, busy, testing, error)
        if current == self.controls:
            return
        self.controls = current
        self.connection.set('실제 GPIO 연결됨' if connected else '화면 LED 시뮬레이션')
        self.connection_button.configure(text='GPIO 연결 해제' if connected else 'GPIO 연결',
                                         state='normal' if available and not busy and not testing else 'disabled')
        for button in self.test_buttons:
            button.configure(state='disabled' if busy or testing else 'normal')
        if not testing:
            self.feedback.set('테스트하려면 카메라를 중지하세요.' if busy else error or 'R·G·B 또는 부저를 눌러 확인하세요.')
