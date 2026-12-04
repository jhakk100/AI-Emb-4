"""비밀번호 숫자패드 창 두 가지. 입력을 받아 on_done으로 넘기기만 하고, 확인·저장은 app.py가 한다.

PasswordDialog    인증할 때: 제한 시간이 지나면 스스로 닫힌다.
                  on_done(kind, digits) · kind: 'entered'(확인) / 'cancel'(취소·창 닫기) / 'timeout'(시간 초과)
NewPasswordDialog 등록자 개인 비밀번호를 정할 때: 같은 번호를 두 번 넣어야 한다. 제한 시간 없음.
                  on_done(digits) · 건너뛰거나 닫으면 on_done(None)
"""

import time
import tkinter as tk
from tkinter import ttk

from password_store import MAX_LENGTH


class Keypad:
    """제목·안내 두 줄·가려진 입력 칸·숫자 버튼·아래 버튼 하나로 된 창."""
    def __init__(self, root, title, message, bottom_text):
        self.digits = ''
        self.finished = False
        self.window = window = tk.Toplevel(root)
        window.title(title)
        window.resizable(False, False)
        window.transient(root)
        window.protocol('WM_DELETE_WINDOW', self.cancel)
        content = ttk.Frame(window, padding=14)
        content.pack(fill='both', expand=True)
        self.message = tk.StringVar(value=message)
        ttk.Label(content, textvariable=self.message, font=('맑은 고딕', 12, 'bold')).pack(anchor='w')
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
        ttk.Button(content, text=bottom_text, command=self.cancel).pack(fill='x', pady=(8, 0))
        window.bind('<Key>', self._key)
        window.update_idletasks()   # 본 창 가운데에 띄움
        x = root.winfo_rootx() + (root.winfo_width() - window.winfo_reqwidth()) // 2
        y = root.winfo_rooty() + (root.winfo_height() - window.winfo_reqheight()) // 2
        window.geometry(f'+{max(0, x)}+{max(0, y)}')
        self._show()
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

    def press(self, digit):
        if not self.finished and len(self.digits) < MAX_LENGTH:
            self.digits += digit
            self._show()

    def erase(self):
        if not self.finished:
            self.digits = self.digits[:-1]
            self._show()

    def submit(self):
        raise NotImplementedError

    def cancel(self):
        raise NotImplementedError

    def _close(self):
        """창을 닫는다. 이미 닫혔으면 False."""
        if self.finished:
            return False
        self.finished = True
        self.digits = ''
        try:
            self.window.grab_release()
            self.window.destroy()
        except tk.TclError:
            pass
        return True


class PasswordDialog(Keypad):
    def __init__(self, root, message, seconds, on_done):
        self.on_done = on_done
        self.deadline = time.monotonic() + seconds
        super().__init__(root, '비밀번호 2차 인증', message, '취소')
        self._tick()

    def _tick(self):
        if self.finished:
            return
        left = self.deadline - time.monotonic()
        if left <= 0:
            self._finish('timeout')
            return
        self.remaining.set(f'남은 시간 {left:.0f}초')
        self.window.after(200, self._tick)

    def submit(self):
        if self.digits:   # 아무것도 넣지 않고 누른 확인은 무시
            self._finish('entered')

    def cancel(self):
        self._finish('cancel')

    def close(self):
        """결과를 알리지 않고 닫기(프로그램 종료 등)."""
        self._finish(None)

    def _finish(self, kind):
        digits = self.digits
        if self._close() and kind is not None:
            self.on_done(kind, digits if kind == 'entered' else '')


class NewPasswordDialog(Keypad):
    def __init__(self, root, name, on_done):
        self.name, self.on_done = name, on_done
        self.first = None
        super().__init__(root, '개인 비밀번호 설정', f'‘{name}’의 개인 비밀번호 {MAX_LENGTH}자리',
                         '건너뛰기 (공용 비밀번호 사용)')
        self.remaining.set('새 비밀번호를 입력하고 확인을 누르세요.')

    def submit(self):
        if self.finished:
            return
        if len(self.digits) != MAX_LENGTH:
            self.remaining.set(f'숫자 {MAX_LENGTH}자리를 모두 입력하세요.')
            return
        if self.first is None:
            self.first, self.digits = self.digits, ''
            self.remaining.set('확인을 위해 한 번 더 입력하세요.')
        elif self.digits != self.first:
            self.first, self.digits = None, ''
            self.remaining.set('두 입력이 다릅니다. 처음부터 다시 입력하세요.')
        else:
            digits = self.digits
            if self._close():
                self.on_done(digits)
            return
        self._show()

    def cancel(self):
        if self._close():
            self.on_done(None)

    def close(self):
        """결과를 알리지 않고 닫기(프로그램 종료 등)."""
        self._close()
