"""Operator controls and the last recorded spoof-test result."""

import tkinter as tk
from tkinter import ttk

from anti_spoof import CHECKS, LABELS, VERDICTS, SpoofSettings, SpoofThresholds
from spoof_motion import MAX_FRAMES, MAX_PAIRS_PER_TURN


MODES = {'off': '꺼짐', 'record': '기록만', 'block': '차단'}
DESCRIPTIONS = {
    'minifasnet': '인쇄 사진이나 휴대폰 화면을 보여주는 위조를 의심할 때 씁니다. '
                 '정면 사진의 영상 패턴을 검사하고, 앙상블에서는 단일 모델과 두 모델 평균을 함께 보여줍니다.',
    'planarity': '인쇄 사진이나 휴대폰 정지 사진을 기울여 고개 돌리기를 흉내 내는 경우를 검사합니다. '
                 '얼굴 안쪽 점들이 평평한 판 위에 있는 것처럼 움직이면 위조를 의심합니다.',
    'background': '폰 화면이나 인쇄물이 통째로 움직이는 경우를 검사합니다. '
                  '얼굴과 그 주변은 함께 움직이고 먼 배경은 다르게 움직이면 위조를 의심합니다.',
    'border': '얼굴을 둘러싼 폰이나 인쇄물의 사각 테두리가 얼굴과 함께 움직이는지 봅니다. '
              '다른 차단 검사에도 위조 신호가 있을 때만 차단에 반영됩니다.',
}
MODE_HELP = ('꺼짐은 검사를 건너뜁니다. 기록만은 결과를 로그에 남깁니다. '
             '차단은 기존 인증이 통과해도 위조 신호가 있으면 거절할 수 있습니다.')


def summary_text(report):
    outcomes = {'accepted': '통과', 'rejected': '거절', 'interrupted': '중단', 'error': '오류'}
    baseline = outcomes.get(report['baseline_outcome'], report['baseline_outcome'])
    effective = outcomes.get(report['effective_outcome'], report['effective_outcome'])
    lines = [f"시도 #{report['auth_attempt_id']} · 기존 {baseline} / 적용 {effective}"]
    for key, label in CHECKS.items():
        check = report['checks'][key]
        verdict = VERDICTS[check['verdict']]
        score = '' if check['score'] is None else f" · {check['score']:.3f}"
        lines.append(f"{label}  {verdict}{score} · {check['processing_ms']:.1f} ms")
        if key == 'minifasnet' and check.get('ensemble') is not None:
            single = check['single']
            single_score = '—' if single['score'] is None else f"{single['score']:.3f}"
            lines.append(f"  단일 모델  {VERDICTS[single['verdict']]} · {single_score} · {single['processing_ms']:.1f} ms")
    for turn in report['motion']['turns']:
        observed = turn['observed_fps']
        fps = '—' if observed is None else f'{observed:.1f}'
        lines.append(f"회전 구간 · {turn['sampled_frames']}장 · 실제 {fps} FPS · 움직인 쌍 {turn['moving_pairs']}개")
    if not report['motion']['turns'] and any(report['checks'][name]['mode'] != 'off' for name in ('planarity', 'background', 'border')):
        lines.append('정면에서 시작한 회전 구간 없음')
    timing = report['timing']
    lines.append(f"추가 처리 {timing['evaluation_ms']+timing['recording_ms']:.1f} ms")
    if report.get('log_error'):
        lines.append('로그 파일 저장 실패')
    return '\n'.join(lines)


class SpoofOptions:
    def __init__(self, root, settings, last_report, apply):
        self.window = window = tk.Toplevel(root)
        window.title('위조 방지 테스트')
        window.transient(root)
        panel = ttk.Frame(window, padding=14)
        panel.pack(fill='both', expand=True)
        self.tabs = ttk.Notebook(panel)
        self.tabs.pack(fill='x')
        modes = ttk.Frame(self.tabs, padding=8)
        self.numbers_tab = ttk.Frame(self.tabs, padding=8)
        self.tabs.add(modes, text='검사 모드')
        self.tabs.add(self.numbers_tab, text='수치 조정')
        self.apply = apply
        self.selections = {}
        ttk.Label(modes, text=MODE_HELP, wraplength=420, justify='left').grid(
            row=0, column=0, columnspan=4, sticky='w', pady=(0, 8))
        for index, (name, label) in enumerate(CHECKS.items()):
            row = 1 + index * 2
            variable = tk.StringVar(master=window, value=getattr(settings, name))
            self.selections[name] = variable
            ttk.Label(modes, text=label).grid(row=row, column=0, sticky='w', padx=(0, 12), pady=(4, 1))
            for column, (mode, caption) in enumerate(MODES.items(), 1):
                ttk.Radiobutton(modes, text=caption, value=mode, variable=variable).grid(
                    row=row, column=column, sticky='w', padx=(0, 8))
            ttk.Label(modes, text=DESCRIPTIONS[name], foreground='#475569', wraplength=420, justify='left').grid(
                row=row+1, column=0, columnspan=4, sticky='w', pady=(0, 5))

        settings_row = 1 + len(CHECKS) * 2
        ttk.Label(modes, text='MiniFASNet 모델').grid(row=settings_row, column=0, sticky='w', pady=4)
        self.ensemble = tk.StringVar(master=window, value='2개 앙상블' if settings.ensemble else '1개')
        ttk.Combobox(modes, state='readonly', textvariable=self.ensemble, values=('1개', '2개 앙상블'), width=14).grid(
            row=settings_row, column=1, columnspan=3, sticky='w')
        ttk.Label(modes, text='팀 테스트 유형').grid(row=settings_row+1, column=0, sticky='w', pady=4)
        self.label = tk.StringVar(master=window, value=LABELS[settings.label])
        ttk.Combobox(modes, state='readonly', textvariable=self.label, values=tuple(LABELS.values()), width=18).grid(
            row=settings_row+1, column=1, columnspan=3, sticky='w')
        self._build_numbers(settings)

        footer = ttk.Frame(panel)
        footer.pack(fill='x', pady=(8, 0))
        ttk.Button(footer, text='다음 시도부터 적용', command=self._apply).pack(side='left')
        self.status = tk.StringVar(master=window, value='')
        ttk.Label(footer, textvariable=self.status, wraplength=245).pack(side='left', padx=(8, 0))
        ttk.Separator(panel).pack(fill='x', pady=10)
        self.result = tk.StringVar(master=window)
        ttk.Label(panel, textvariable=self.result, wraplength=410, justify='left').pack(anchor='w')
        self.show_report(last_report)

    def _build_numbers(self, settings):
        tab = self.numbers_tab
        ttk.Label(tab, text='기준은 0~1입니다. 낮추면 해당 신호를 더 쉽게 감지합니다. '
                            '약한 신호는 테두리 신호와 함께 차단에 쓰일 수 있습니다.', wraplength=400).grid(
            row=0, column=0, columnspan=3, sticky='w', pady=(0, 8))
        for column, title in enumerate(('검사', '약한 신호 기준', '위조 의심 기준')):
            ttk.Label(tab, text=title).grid(row=1, column=column, sticky='w', padx=(0, 8))
        self.score_inputs = {}
        for row, (name, title) in enumerate(CHECKS.items(), 2):
            ttk.Label(tab, text=title).grid(row=row, column=0, sticky='w', padx=(0, 8), pady=3)
            self.score_inputs[name] = tuple(tk.StringVar(master=self.window) for _ in range(2))
            for column, variable in enumerate(self.score_inputs[name], 1):
                ttk.Spinbox(tab, from_=0, to=1, increment=.01, textvariable=variable, width=9).grid(
                    row=row, column=column, sticky='w', padx=(0, 8))

        row = 2 + len(CHECKS)
        ttk.Separator(tab).grid(row=row, column=0, columnspan=3, sticky='ew', pady=8)
        self.min_frames = tk.StringVar(master=self.window)
        self.min_pairs = tk.StringVar(master=self.window)
        for offset, (label, variable, low, high) in enumerate((
                ('최소 수집 프레임 수', self.min_frames, 2, MAX_FRAMES),
                ('최소 유효 비교 쌍 수', self.min_pairs, 1, MAX_PAIRS_PER_TURN)), 1):
            ttk.Label(tab, text=label).grid(row=row+offset, column=0, sticky='w', pady=3)
            ttk.Spinbox(tab, from_=low, to=high, increment=1, format='%.0f', textvariable=variable, width=9).grid(
                row=row+offset, column=1, sticky='w')
        ttk.Label(tab, text='움직임 검사에서 수집량이 기준보다 적으면 판정 불가로 기록합니다.',
                  wraplength=400).grid(row=row+3, column=0, columnspan=3, sticky='w', pady=4)
        ttk.Button(tab, text='수치 기본값 복원', command=self._reset_numbers).grid(row=row+4, column=0, sticky='w')
        self._set_numbers(settings)

    def _set_numbers(self, settings):
        for name, variables in self.score_inputs.items():
            for variable, value in zip(variables, getattr(settings.thresholds, name)):
                variable.set(str(value))
        self.min_frames.set(str(settings.motion_min_frames))
        self.min_pairs.set(str(settings.motion_min_pairs))

    def _reset_numbers(self):
        self._set_numbers(SpoofSettings())
        self.status.set('기본 수치를 불러왔습니다. 적용 버튼을 누르세요.')

    def _apply(self):
        label = next(key for key, name in LABELS.items() if self.label.get() == name)
        try:
            limits = {name: tuple(float(value.get()) for value in values) for name, values in self.score_inputs.items()}
            frames, pairs = int(self.min_frames.get()), int(self.min_pairs.get())
        except ValueError:
            self.tabs.select(self.numbers_tab)
            self.status.set('점수 기준에 숫자를, 프레임 수와 쌍 수에 정수를 입력하세요.')
            return
        try:
            settings = SpoofSettings(**{name: state.get() for name, state in self.selections.items()},
                                     ensemble=self.ensemble.get() == '2개 앙상블', label=label,
                                     thresholds=SpoofThresholds(**limits), motion_min_frames=frames, motion_min_pairs=pairs)
        except ValueError as exc:
            self.tabs.select(self.numbers_tab)
            self.status.set(str(exc))
            return
        self.status.set(self.apply(settings))

    def show_report(self, report):
        self.result.set(summary_text(report) if report else '아직 기록된 위조 방지 결과가 없습니다.')
