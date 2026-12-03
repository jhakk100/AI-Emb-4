"""Per-attempt presentation-attack checks and their recorded decision policy."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
from time import perf_counter

import cv2
import numpy as np

from minifasnet import MODELS, face_blob
from spoof_motion import MAX_FRAMES, MAX_PAIRS_PER_TURN, MIN_FRAMES, MIN_PAIRS, MotionFrame, Turn, analyze_turns


CHECKS = {'minifasnet': 'MiniFASNet', 'planarity': '2D 평면성',
          'background': '얼굴·배경 움직임', 'border': '폰·사진 테두리'}
VERDICTS = {'suspect': '위조 의심', 'weak': '약한 신호', 'clear': '위조 신호 없음',
            'inconclusive': '판정 불가', 'off': '꺼짐'}
LABELS = {'unlabeled': '미분류', 'genuine': '정상 인증', 'print': '인쇄 사진',
          'phone_photo': '휴대폰 정지 사진', 'replay': '재생 영상'}
LOG_DIR = Path(__file__).resolve().parents[1] / 'logs' / 'spoof_tests'
RUNTIME = f'{platform.system()}/{platform.machine()}'


@dataclass(frozen=True)
class SpoofThresholds:
    minifasnet: tuple[float, float] = (.65, .80)
    planarity: tuple[float, float] = (.82, .92)
    background: tuple[float, float] = (.55, .77)
    border: tuple[float, float] = (.55, .70)

    def __post_init__(self):
        for name, label in CHECKS.items():
            weak, suspect = getattr(self, name)
            if not 0 <= weak <= suspect <= 1:
                raise ValueError(f'{label}의 점수 기준은 0~1이며 약한 신호 기준은 위조 의심 기준 이하여야 합니다.')


@dataclass(frozen=True)
class SpoofSettings:
    minifasnet: str = 'record'
    planarity: str = 'record'
    background: str = 'record'
    border: str = 'record'
    ensemble: bool = True
    label: str = 'unlabeled'
    thresholds: SpoofThresholds = SpoofThresholds()
    motion_min_frames: int = MIN_FRAMES
    motion_min_pairs: int = MIN_PAIRS

    def __post_init__(self):
        if type(self.motion_min_frames) is not int or not 2 <= self.motion_min_frames <= MAX_FRAMES:
            raise ValueError(f'최소 수집 프레임 수는 2~{MAX_FRAMES} 사이의 정수여야 합니다.')
        if type(self.motion_min_pairs) is not int or not 1 <= self.motion_min_pairs <= MAX_PAIRS_PER_TURN:
            raise ValueError(f'최소 유효 비교 쌍 수는 1~{MAX_PAIRS_PER_TURN} 사이의 정수여야 합니다.')

    @property
    def enabled(self):
        return any(getattr(self, name) != 'off' for name in CHECKS)


def _reading(limits, score, elapsed_ms, reason=None, **fields):
    weak, strong = limits
    verdict = ('inconclusive' if score is None else 'suspect' if score >= strong else
               'weak' if score >= weak else 'clear')
    return dict(score=score, verdict=verdict, processing_ms=round(elapsed_ms, 2), reason=reason,
                thresholds={'weak': weak, 'suspect': strong}, **fields)


def blocking_checks(checks, armed):
    independent = set(CHECKS)-{'border'}
    blockers = [name for name in CHECKS if name in armed & independent and checks[name]['verdict'] == 'suspect']
    # A border may corroborate weak evidence from a separate armed detector.
    # Record-only results never contribute to the actual decision.
    if 'border' in armed and checks['border']['verdict'] == 'suspect':
        corroborating = [name for name in CHECKS if name in armed & independent and checks[name]['verdict'] == 'weak']
        if corroborating or blockers:
            blockers.extend(corroborating)
            blockers.append('border')
    return blockers


class SpoofAttempt:
    def __init__(self, settings, model, fps):
        self.settings, self.model, self.fps = settings, model, fps
        self.started = perf_counter()
        self.motion = {name for name in ('planarity', 'background', 'border') if getattr(settings, name) != 'off'}
        self.front = None
        self.front_error = 'front_frame_unavailable'
        self.front_ms = 0.
        self.motion_prep_ms = 0.
        self.anchor = None
        self.turns = []
        self.unanchored_turns = set()
        self.current = None
        self.last_step = None
        self.motion_input_errors = 0
        self.report = None

    def capture_front(self, frame, box, *, confirmed=False):
        if self.settings.minifasnet == 'off' or (self.front is not None and not confirmed):
            return
        started = perf_counter()
        try:
            self.front = {name: face_blob(frame, box, scale)
                          for name, scale, _ in MODELS[:2 if self.settings.ensemble else 1]}
            self.front_error = None
        except (cv2.error, ValueError):
            if self.front is None:
                self.front_error = 'invalid_face_crop'
        finally:
            self.front_ms += (perf_counter()-started)*1000

    def set_neutral(self, frame, box, now):
        if not self.motion:
            return
        started = perf_counter()
        try:
            self.anchor = MotionFrame.from_frame(frame, box, now)
        except cv2.error:
            self.anchor = None
            self.motion_input_errors += 1
        finally:
            self.motion_prep_ms += (perf_counter()-started)*1000

    def observe(self, frame, box, now, step, direction):
        if not self.motion or direction in (None, 'front'):
            return
        started = perf_counter()
        try:
            if self.last_step != step:
                self.last_step = step
                if self.anchor is None:
                    self.current = None
                    self.unanchored_turns.add(direction)
                    return
                self.current = Turn(direction, self.anchor)
                self.turns.append(self.current)
                self.anchor = None
            if self.current is not None:
                self.current.add(frame, box, now)
        except cv2.error:
            self.motion_input_errors += 1
        finally:
            self.motion_prep_ms += (perf_counter()-started)*1000

    def capture_direction(self, direction, frame, box, now):
        if direction == 'front':
            self.set_neutral(frame, box, now)
        elif self.current is not None:
            self.current.completed = True
            self.current = None

    def _mini(self):
        started = perf_counter()
        data = {}
        if self.front and self.model is not None:
            self.model.prepare(self.settings.ensemble)
            data = self.model.predict(self.front)
        single_name = MODELS[0][0]
        single = data.get(single_name, {})
        single_vector = single.get('probabilities')
        single_reason = single.get('reason') or self.front_error or 'model_unavailable'
        limits = self.settings.thresholds.minifasnet
        single_reading = _reading(limits, None if single_vector is None else 1-single_vector[1],
                                  single.get('processing_ms', 0), single_reason if single_vector is None else None)
        ensemble_reading = None
        if self.settings.ensemble:
            vectors = [data.get(name, {}).get('probabilities') for name, _, _ in MODELS]
            both = all(probs is not None for probs in vectors)
            ensemble_reading = _reading(limits, 1-float(np.mean([p[1] for p in vectors])) if both else None,
                                        sum(row['processing_ms'] for row in data.values()),
                                        None if both else self.front_error or 'ensemble_model_unavailable')
        selected = ensemble_reading if self.settings.ensemble else single_reading
        return selected | dict(single=single_reading, ensemble=ensemble_reading, models=data,
                               mode=self.settings.minifasnet, crop_ms=round(self.front_ms, 2),
                               inference_total_ms=round((perf_counter()-started)*1000, 2),
                               model_prepare_ms=self.model.prepare_ms if self.model is not None else {})

    def evaluate(self):
        if self.report is not None:
            return self.report
        started = perf_counter()
        checks = {name: dict(mode='off', score=None, verdict='off', reason=None, processing_ms=0.) for name in CHECKS}
        if self.settings.minifasnet != 'off':
            checks['minifasnet'] = self._mini()
        min_frames, min_pairs = self.settings.motion_min_frames, self.settings.motion_min_pairs
        data, times, flow_ms, coverage, pairs = analyze_turns(self.turns, self.motion, min_frames=min_frames)
        for name in self.motion:
            values = data[name]
            enough = len(values) >= min_pairs
            reason = (None if enough else 'front_to_turn_unavailable' if not self.turns else
                      'too_few_frames' if max(len(t.frames) for t in self.turns) < min_frames else
                      'too_few_moving_pairs' if sum(t['moving_pairs'] for t in coverage) < min_pairs else
                      'too_few_usable_pairs')
            checks[name] = _reading(getattr(self.settings.thresholds, name),
                                    float(np.median(values)) if enough else None, times[name], reason,
                                    mode=getattr(self.settings, name), usable_pairs=len(values))
        armed = {name for name in CHECKS if getattr(self.settings, name) == 'block'}
        tested = {name for name in CHECKS if getattr(self.settings, name) != 'off'}
        self.report = dict(
            schema=1, setup=asdict(self.settings), target_fps=self.fps, checks=checks, runtime=RUNTIME,
            blocking_checks=blocking_checks(checks, armed),
            hypothetical_blocking_checks=blocking_checks(checks, tested),
            timing=dict(evaluation_ms=round((perf_counter()-started)*1000, 2),
                        elapsed_to_evaluation_ms=round((started-self.started)*1000, 2),
                        shared_flow_ms=round(flow_ms, 2), recording_ms=round(self.front_ms+self.motion_prep_ms, 2)),
            motion=dict(turns=coverage, unanchored_directions=sorted(self.unanchored_turns), pairs=pairs,
                        input_errors=self.motion_input_errors,
                        min_sampled_frames=min_frames, min_usable_pairs=min_pairs),
        )
        return self.report


def write_spoof_result(report, directory=LOG_DIR):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    day = datetime.now(timezone.utc).strftime('%Y%m%d')
    with (directory / f'spoof-{day}.jsonl').open('a', encoding='utf-8', newline='\n') as log:
        log.write(json.dumps(dict(event='anti_spoof', recorded_at=datetime.now(timezone.utc).isoformat(), **report),
                             ensure_ascii=False, allow_nan=False) + '\n')
