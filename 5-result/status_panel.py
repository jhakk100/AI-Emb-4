"""화면 RGB LED, 1~5단계 상태와 별도 얼굴등록단계 표시."""

import time
import tkinter as tk
from tkinter import ttk

COLORS = {"off": "#64748b", "white": "#ffffff", "yellow": "#facc15",
          "blue": "#38bdf8", "green": "#4ade80", "red": "#fb7185", "purple": "#c084fc"}
GPIO_COLORS = {"off": (0, 0, 0), "white": (1, 1, 1), "yellow": (1, 1, 0), "blue": (0, 0, 1),
               "green": (0, 1, 0), "red": (1, 0, 0), "purple": (1, 0, 1)}


class StatusPanel(ttk.Frame):
    def __init__(self, parent, led_parent=None):
        super().__init__(parent)
        self.color, self.blink = "off", False
        top = ttk.Frame(self if led_parent is None else led_parent)
        if led_parent is None:
            top.pack(fill="x")
        else:
            top.pack(side='left', padx=(0, 6))
        self.led = tk.Canvas(top, width=28, height=28, bg="#f1f5f9", highlightthickness=0)
        self.led.pack(side="left")
        self.bulb = self.led.create_oval(6, 6, 22, 22, fill=COLORS["off"], outline="#334155", width=2)
        self.led_text = tk.StringVar(value="화면 LED · 카메라 꺼짐")
        self.led_source = '화면 LED'
        ttk.Label(top, textvariable=self.led_text, font=("맑은 고딕", 11, "bold")).pack(side="left", padx=6)
        self.phase = tk.StringVar(value="현재 단계: 카메라 시작 대기")
        row = ttk.Frame(self)
        row.pack(fill="x")
        self.details, self.stage_labels = [], []
        self.stage5_color = "off"
        self.enrollment_active = False
        for index, title in enumerate(("1 · 대기 조건", "2 · 검출 / Crop", "3 · 임베딩", "4 · DB / 인증", "5 · 결과 처리")):
            card = ttk.Frame(row, padding=(7, 4))
            card.grid(row=0, column=index, sticky="nsew", padx=(0, 4))
            row.columnconfigure(index, weight=1, uniform="stage")
            ttk.Label(card, text=title, font=("맑은 고딕", 10, "bold")).pack(anchor="w")
            detail = tk.StringVar(value="대기")
            label = ttk.Label(card, textvariable=detail, wraplength=115, foreground="#64748b")
            label.pack(anchor="w")
            self.details.append(detail)
            self.stage_labels.append(label)
    def set_enrollment(self, active):
        if active and not self.enrollment_active:
            for stage in range(1, 6):
                self.set_stage(stage, '등록 중 · 실행 안 함')
        self.enrollment_active = active
        if active:
            self.phase.set('현재 단계: 얼굴등록')

    def set_led(self, color, text, blink=False):
        self.color, self.blink = color, blink
        self.led_text.set(f'{self.led_source} · {text}')

    def set_output(self, rgb):
        if isinstance(rgb, tuple):
            actual = next((color for color, value in GPIO_COLORS.items() if rgb == value), 'off')
            self.led.itemconfigure(self.bulb, fill=COLORS[actual] if actual != 'off' else '#334155')
        else:
            self.tick()

    def set_stage(self, stage, detail, color="off"):
        if self.enrollment_active:
            return
        self.details[stage - 1].set(detail)
        text_colors = {"off": "#64748b", "white": "#64748b", "yellow": "#a16207",
                       "blue": "#0369a1", "green": "#15803d", "red": "#be123c", "purple": "#7e22ce"}
        self.stage_labels[stage - 1].configure(foreground=text_colors[color])
        if stage == 5:
            self.stage5_color = color

    def idle(self, text="카메라 시작 대기"):
        if self.enrollment_active:
            return
        self.set_enrollment(False)
        self.phase.set(f"현재 단계: {text}")
        self.set_led("off", text)
        for stage in range(1, 6):
            self.set_stage(stage, "대기")

    def tick(self):
        lit = not self.blink or int(time.monotonic() * 2) % 2 == 0
        self.led.itemconfigure(self.bulb, fill=COLORS[self.color] if lit else "#334155")
