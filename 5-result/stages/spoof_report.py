"""Summarize labeled 5-result spoof-test logs without using face data."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median
import sys

from anti_spoof import CHECKS, LABELS, LOG_DIR, SpoofThresholds
from auth_diagnostics import LOG_DIR as DIAGNOSTICS_DIR


def read_reports(paths):
    files = sorted({file.resolve() for path in paths for file in (path.glob('*.jsonl') if path.is_dir() else (path,))})
    for file in files:
        with file.open(encoding='utf-8') as stream:
            for number, line in enumerate(stream, 1):
                try:
                    report = json.loads(line)
                except json.JSONDecodeError as exc:
                    print(f'{file.name}:{number} · 로그 한 줄을 읽을 수 없습니다. ({exc.msg})', file=sys.stderr)
                    continue
                if isinstance(report, dict) and report.get('event') == 'anti_spoof':
                    yield report


def summarize(reports):
    groups = defaultdict(list)
    defaults = SpoofThresholds()
    for report in reports:
        resolution = '×'.join(str(axis) for axis in report['camera_size'])
        settings = report['setup']
        modes = tuple(settings[name] for name in CHECKS)
        thresholds = settings.get('thresholds', {})
        limits = tuple(tuple(thresholds.get(name, getattr(defaults, name))) if mode != 'off' else ()
                       for name, mode in zip(CHECKS, modes))
        motion = report['motion']
        motion_minimums = ((motion['min_sampled_frames'], motion['min_usable_pairs'])
                           if any(mode != 'off' for mode in modes[1:]) else ())
        key = (settings['label'], report['runtime'], resolution, report['target_fps'],
               modes, settings['ensemble'] and settings['minifasnet'] != 'off', limits, motion_minimums)
        groups[key].append(report)
    for (label, runtime, resolution, fps, modes, ensemble, limits, motion_minimums), rows in sorted(groups.items()):
        completed = [row for row in rows if row['baseline_outcome'] in ('accepted', 'rejected')]
        accepted = [row for row in completed if row['baseline_outcome'] == 'accepted']
        actual = sum(row['effective_outcome'] == 'rejected' for row in accepted)
        potential = sum(bool(row['hypothetical_blocking_checks']) for row in accepted)
        impact = '추가 오거부' if label == 'genuine' else '추가 탐지' if label != 'unlabeled' else '추가 거절'
        yield f"{LABELS[label]} · {runtime} · {resolution} / {fps} FPS"
        captions = {'off': '꺼짐', 'record': '기록만', 'block': '차단'}
        first = 'MiniFASNet 앙상블' if ensemble else 'MiniFASNet 단일'
        yield '  설정 ' + ' / '.join(f'{name} {captions[mode]}' for name, mode in zip((first, *tuple(CHECKS.values())[1:]), modes))
        if any(limits):
            yield '  약한 신호 / 위조 의심 기준 · ' + ' · '.join(
                f'{caption} {pair[0]:g}/{pair[1]:g}' for caption, pair in zip(CHECKS.values(), limits) if pair)
        if motion_minimums:
            yield f'  회전 구간 최소 프레임 {motion_minimums[0]}장 · 최소 유효 비교 쌍 {motion_minimums[1]}개'
        yield f'  기존 통과 {len(accepted)}/{len(completed)} · 중단·오류 {len(rows)-len(completed)} · {impact} 실제 {actual}, 측정한 검사 전부 차단 시 {potential}'
        for name, caption in (*CHECKS.items(), ('single', 'MiniFASNet 단일'), ('ensemble', 'MiniFASNet 앙상블')):
            nested = name in ('single', 'ensemble')
            terminal = [(row['checks']['minifasnet'].get(name) if nested else row['checks'][name]) for row in rows]
            potential_cases = [(row['checks']['minifasnet'].get(name) if nested else row['checks'][name]) for row in accepted]
            tests = [check for check in terminal if check and check['verdict'] != 'off']
            if not tests:
                continue
            verdicts = [check['verdict'] for check in potential_cases if check and check['verdict'] not in ('off', 'inconclusive')]
            unknown = sum(check['verdict'] == 'inconclusive' for check in tests)
            timing = median(check['processing_ms'] for check in tests)
            description = '보조 신호' if name == 'border' else '독립 위조 의심'
            yield f"  {caption} · 기존 통과 중 {description} {verdicts.count('suspect')}/{len(verdicts)} · 판정 불가 {unknown}/{len(tests)} · 중앙 {timing:.1f} ms"
        delays = sorted(row['timing']['evaluation_ms']+row['timing']['recording_ms'] for row in completed)
        if delays:
            yield f'  추가 처리 중앙값 {median(delays):.1f} ms / P95 {delays[math.ceil(.95*len(delays))-1]:.1f} ms'
        motion_rows = [row for row in rows if any(row['checks'][name]['mode'] != 'off'
                                                 for name in ('planarity', 'background', 'border'))]
        if motion_rows:
            turns = [turn for row in motion_rows for turn in row['motion']['turns']]
            no_turn = sum(not row['motion']['turns'] for row in motion_rows)
            yield f'  회전 수집 {len(turns)}구간 · 정면 시작 구간 없는 시도 {no_turn}/{len(motion_rows)}'
            if turns:
                fps_values = [turn['observed_fps'] for turn in turns if turn['observed_fps'] is not None]
                fps_text = f'{median(fps_values):.1f}' if fps_values else '—'
                yield f"  구간당 샘플 중앙값 {median(turn['sampled_frames'] for turn in turns):g}장 · 실제 FPS 중앙값 {fps_text}"
                for name in ('planarity', 'background', 'border'):
                    pairs = [(turn['usable_pairs'][name], row['motion']['min_usable_pairs'])
                             for row in motion_rows for turn in row['motion']['turns'] if name in turn['usable_pairs']]
                    if pairs:
                        yield f'    {CHECKS[name]} · 충분한 비교 쌍 {sum(count >= minimum for count, minimum in pairs)}/{len(pairs)}구간'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs', nargs='*', type=Path, help='JSONL 파일 또는 로그 폴더')
    args = parser.parse_args(argv)
    paths = args.logs or [directory for directory in (DIAGNOSTICS_DIR, LOG_DIR) if directory.is_dir()]
    try:
        lines = list(summarize(read_reports(paths)))
    except OSError as exc:
        parser.error(str(exc))
    print('\n'.join(lines) if lines else '위조 방지 검사 로그가 없습니다.')


if __name__ == '__main__':
    main()
