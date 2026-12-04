"""비밀번호 2차 인증 창. 숫자패드로 입력하고, 제한 시간이 지나면 스스로 닫힌다.

창은 입력을 받아 on_done(kind, digits)로 넘기기만 한다. 맞는지 확인하고 문을 여는 일은 app.py가 한다.
kind: 'entered'(확인 누름) / 'cancel'(취소·창 닫기) / 'timeout'(제한 시간 초과)
"""

import time
import tkinter as tk
from tkinter import ttk

from password_store import MAX_LENGTH


class PasswordDialog:
    def __init__(self, root, message, seconds, on_done):
        self.on_done = on_done
        self.digits = ''
        self.finished = False
        self.deadline = time.monotonic() + seconds
        self.window = window = tk.Toplevel(root)
        window.title('비밀번호 2차 인증')
        window.resizable(False, False)
        window.transient(root)
        window.protocol('WM_DELETE_WINDOW', self.cancel)
        content = ttk.Frame(window, padding=14)
        content.pack(fill='both', expand=True)
        ttk.Label(content, text=message, font=('맑은 고딕', 12, 'bold')).pack(anchor='w')
        self.remaining = tk.StringVar()
        ttk.Label(content, textvariable=self.remaining).pack(anchor='w', pady=(2, 8))
        self.masked = tk.StringVar()
        ttk.Label(content, textvariable=self.masked, font=('맑은 고딕', 22, 'bold'), anchor='center',
                  relief='sunken', padding=6).pack(fill='x', pady=(0, 8))
        pad = ttk.Frame(content)
        pad.pack()
        keys = ('1', '2', '3', '4', '5', '6', '7', '8', '9', '지우기', '0', '확인')
        for index, key in enumerate(keys):
            command = (self.erase if key == '지우기' else self.submit if key == '확인'
                       else lambda digit=key: self.press(digit))
            ttk.Button(pad, text=key, width=7, command=command).grid(row=index//3, column=index % 3,
                                                                     padx=3, pady=3, ipady=8)
        ttk.Button(content, text='취소', command=self.cancel).pack(fill='x', pady=(8, 0))
        window.bind('<Key>', self._key)
        window.update_idletasks()   # 본 창 가운데에 띄움
        x = root.winfo_rootx() + (root.winfo_width() - window.winfo_reqwidth()) // 2
        y = root.winfo_rooty() + (root.winfo_height() - window.winfo_reqheight()) // 2
        window.geometry(f'+{max(0, x)}+{max(0, y)}')
        self._show()
        self._tick()
        window.after(50, self._focus)

    def _focus(self):
        # 창이 화면에 뜬 뒤에만 입력을 잡을 수 있다. 실패해도 창은 그대로 쓸 수 있다.
        if self.finished:
            return
        try:
            self.window.grab_set()
            self.window.focus_force()
        except tk.TclError:
            pass

    def _key(self, event):
        if event.keysym in ('Return', 'KP_Enter'):
            self.submit()
        elif event.keysym == 'Escape':
            self.cancel()
        elif event.keysym == 'BackSpace':
            self.erase()
        elif len(event.char) == 1 and event.char.isascii() and event.char.isdigit():
            self.press(event.char)

    def _show(self):
        self.masked.set('*' * len(self.digits) or ' ')

    def _tick(self):
        if self.finished:
            return
        left = self.deadline - time.monotonic()
        if left <= 0:
            self._finish('timeout')
            return
        self.remaining.set(f'남은 시간 {left:.0f}초')
        self.window.after(200, self._tick)

    def press(self, digit):
        if not self.finished and len(self.digits) < MAX_LENGTH:
            self.digits += digit
            self._show()

    def erase(self):
        if not self.finished:
            self.digits = self.digits[:-1]
            self._show()

    def submit(self):
        if self.digits:   # 아무것도 넣지 않고 누른 확인은 무시
            self._finish('entered')

    def cancel(self):
        self._finish('cancel')

    def close(self):
        """결과를 알리지 않고 닫기(프로그램 종료 등)."""
        self._finish(None)

    def _finish(self, kind):
        if self.finished:
            return
        self.finished = True
        digits, self.digits = self.digits, ''
        try:
            self.window.grab_release()
            self.window.destroy()
        except tk.TclError:
            pass
        if kind is not None:
            self.on_done(kind, digits if kind == 'entered' else '')
