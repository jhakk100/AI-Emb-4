"""RGB LED와 부저를 따로 켜 보는 Tkinter 창."""

from contextlib import ExitStack
from functools import partial
import sys

try:
    import tkinter as tk
    from tkinter import messagebox, ttk
except ImportError as exc:
    raise SystemExit('Tkinter가 필요합니다. sudo apt install python3-tk') from exc

from gpio_outputs import load_gpio
from gpio_test import LED_COLORS, buzzer_output, led_output, load_settings


class GpioTestWindow:
    def __init__(self, root, settings, gpio):
        self.root = root
        self.settings = settings
        self.gpio = gpio
        self.outputs = ExitStack()
        self.output_errors = (OSError, RuntimeError, ValueError, KeyError, gpio.exc.GPIOZeroError)
        self.timer = None
        self.status = tk.StringVar(master=root, value='테스트할 버튼을 누르세요.')
        self.buttons = []

        root.title('GPIO 테스트')
        root.minsize(330, 0)
        root.protocol('WM_DELETE_WINDOW', self.close)

        panel = ttk.Frame(root, padding=20)
        panel.pack(fill='both', expand=True)
        styles = (('R', '#a62a3c'), ('G', '#16674a'), ('B', '#2454a3'))
        for column, ((name, _, color), (letter, background)) in enumerate(zip(LED_COLORS, styles)):
            label = f'{letter} · {name}'
            button = tk.Button(panel, text=label, command=partial(self.start, name, color),
                               background=background, foreground='white',
                               activebackground=background, activeforeground='white',
                               disabledforeground='white', relief='flat', padx=10, pady=12)
            button.grid(row=0, column=column, sticky='ew', padx=3)
            panel.columnconfigure(column, weight=1, uniform='colors')
            self.buttons.append(button)

        buzzer = ttk.Button(panel, text='부저 울리기', command=partial(self.start, '부저'))
        buzzer.grid(row=1, column=0, columnspan=3, sticky='ew', padx=3, pady=(12, 0), ipady=5)
        self.buttons.append(buzzer)
        ttk.Label(panel, textvariable=self.status, anchor='center').grid(
            row=2, column=0, columnspan=3, sticky='ew', pady=(14, 0))

    def start(self, name, color=None):
        if self.timer is not None:
            return
        try:
            if color is None:
                play, _ = self.outputs.enter_context(buzzer_output(self.settings, self.gpio))
                play()
                duration_ms = 250
            else:
                led = self.outputs.enter_context(led_output(self.settings, self.gpio))
                led.color = color
                duration_ms = 1000
        except self.output_errors as exc:
            self.finish()
            self.show_error(exc)
            return

        self.timer = self.root.after(duration_ms, self.finish)
        self.status.set(f'{name} 테스트 중')
        for button in self.buttons:
            button.configure(state='disabled')

    def finish(self):
        self.timer = None
        try:
            self.outputs.close()
        except self.output_errors as exc:
            self.show_error(exc)
        else:
            self.status.set('테스트 완료')
        finally:
            for button in self.buttons:
                button.configure(state='normal')

    def show_error(self, error):
        self.status.set('GPIO 오류')
        messagebox.showerror('GPIO 오류', f'핀 설정과 GPIO 사용 상태를 확인하세요.\n\n{error}',
                             parent=self.root)

    def close(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
        try:
            self.outputs.close()
        finally:
            self.root.destroy()


def main():
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f'테스트 창을 열 수 없습니다. 라즈베리파이 데스크톱 터미널에서 실행하세요. ({exc})',
              file=sys.stderr)
        return 1

    try:
        gpio = load_gpio()
        settings = load_settings()
    except (OSError, RuntimeError, ValueError) as exc:
        root.withdraw()
        messagebox.showerror('GPIO 테스트', str(exc), parent=root)
        root.destroy()
        return 1

    window = GpioTestWindow(root, settings, gpio)
    with window.outputs:
        root.mainloop()
    return 0


if __name__ == '__main__':
    sys.exit(main())
