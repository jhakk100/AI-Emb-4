# 발표·보고서용 수치 정리. 기존 DB와 로그를 읽기만 하고 아무것도 바꾸지 않는다.
# 필수 모듈: 5-result/.venv에 이미 설치된 것(OpenCV, numpy). 인증 코드는 실행하지 않는다.
#   1) 등록 DB 규모·스펙      2) 등록용/평가용 자료 구분
#   3) 기준값별 오승인·오거부율  4) 단계별 처리 시간
# 사용법 (5-result 폴더에서, .venv의 python):
#   python report.py                              기본 DB(stages/data/faces.sqlite3)와 logs/ 사용
#   python report.py --db team-test/faces.sqlite3  다른 DB 지정
#   python report.py --out report.md               화면 출력과 같은 내용을 파일로도 저장
#   python report.py --hide-names                  이름 대신 등록자1, 등록자2로 표시
# 3)은 '인증 시도 확인' 화면에서 실제 인물을 표시한 시도만 계산한다. 4)는 '인증 10회 진단' 로그가 있어야 한다.

from pathlib import Path
from statistics import mean, median
import argparse
import csv
import json
import shutil
import sqlite3
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'stages'))

DEFAULT_DB = ROOT / 'stages' / 'data' / 'faces.sqlite3'
DEFAULT_LOGS = ROOT / 'logs'
DIRECTION_NAMES = {'front': '정면', 'up': '위', 'left': '좌', 'right': '우', 'down': '아래'}
THRESHOLDS = (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)


def table(header, rows):
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    lines += ['| ' + ' | '.join(str(cell) for cell in row) + ' |' for row in rows]
    return lines


def percent(count, total):
    return '—' if not total else f'{count/total:.1%} ({count}/{total})'


def open_copy(path, folder):
    """원본을 건드리지 않도록 임시 폴더에 복사한 DB를 연다(WAL 보조 파일 포함)."""
    path = Path(path)
    if not path.is_file():
        raise RuntimeError(f'DB 파일이 없습니다: {path}')
    for suffix in ('', '-wal', '-shm'):
        source = Path(str(path) + suffix)
        if source.is_file():
            shutil.copy2(source, Path(folder) / (path.name + suffix))
    connection = sqlite3.connect(Path(folder) / path.name)
    connection.row_factory = sqlite3.Row
    return connection


def tables(connection):
    return {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def crop_size(jpeg):
    try:
        import cv2
        import numpy as np
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        return None if image is None else (image.shape[1], image.shape[0])
    except ImportError:
        return None


def size_range(sizes):
    sizes = [size for size in sizes if size]
    if not sizes:
        return '—'
    widths, heights = [size[0] for size in sizes], [size[1] for size in sizes]
    low, high = f'{min(widths)}×{min(heights)}', f'{max(widths)}×{max(heights)}'
    return low if low == high else f'{low} ~ {high}'


def aliases(connection, hide):
    names = [row[0] for row in connection.execute('SELECT name FROM people ORDER BY name')]
    return {name: f'등록자{index}' if hide else name for index, name in enumerate(names, 1)}


def database_section(connection, shown):
    lines = ['## 1. 등록 DB 규모·스펙', '']
    rows, total, frames, crops, dimensions, points = [], 0, set(), [], set(), set()
    for name, label in shown.items():
        samples = connection.execute('SELECT direction, image_size, crop_jpeg, embedding, mesh FROM directional_samples '
                                     'WHERE person=?', (name,)).fetchall()
        counts = {}
        person_crops = []
        for sample in samples:
            counts[sample['direction']] = counts.get(sample['direction'], 0) + 1
            frames.add('×'.join(str(value) for value in json.loads(sample['image_size'])))
            person_crops.append(crop_size(sample['crop_jpeg']))
            dimensions.add(len(json.loads(sample['embedding'])))
            points.add(len(json.loads(sample['mesh'])))
        crops += person_crops
        total += len(samples)
        directions = ' · '.join(f'{DIRECTION_NAMES.get(key, key)} {count}' for key, count in sorted(counts.items()))
        rows.append((label, len(samples), directions or '방향 사진 없음', size_range(person_crops)))
    lines += table(('등록자', '등록 사진 수', '방향별 장수', '얼굴 사진 크기(가로×세로)'), rows) if rows else ['등록된 사람이 없습니다.']
    grids = connection.execute('SELECT COUNT(*) FROM face_grids').fetchone()[0]
    models = connection.execute('SELECT COUNT(*) FROM face_models').fetchone()[0]
    lines += ['', f'- 등록 인원: {len(shown)}명, 등록 사진 합계: {total}장',
              f'- 촬영 영상 크기: {", ".join(sorted(frames)) or "—"}',
              f'- 저장한 얼굴 사진 크기: {size_range(crops)} (검출 상자로 얼굴만 잘라 저장, 사람·거리에 따라 다름)',
              f'- 임베딩 차원: {", ".join(str(value) for value in sorted(dimensions)) or "—"}',
              f'- Face Mesh 점 개수: {", ".join(str(value) for value in sorted(points)) or "—"}',
              f'- 방향별 대표 grid: {grids}개, 통합 3D 모델: {models}개', '']
    return lines


def attempts(connection):
    if 'auth_attempts' not in tables(connection):
        return []
    rows = connection.execute('SELECT * FROM auth_attempts ORDER BY id').fetchall()
    return [dict(row) | {'scores': json.loads(row['score_candidates'] or '{}')} for row in rows]


def split_section(connection, shown, records):
    enrolled = connection.execute('SELECT COUNT(*) FROM directional_samples').fetchone()[0]
    saved = connection.execute('SELECT COUNT(*) FROM observations').fetchone()[0]
    genuine = sum(row['verified_kind'] == 'registered' for row in records)
    visitor = sum(row['verified_kind'] == 'visitor' for row in records)
    diagnostic = sum(bool(row['diagnostic']) for row in records)
    lines = ['## 2. 등록용 / 평가용 자료 구분', '']
    lines += table(('구분', '내용', '수량'), (
        ('등록용', '사용자 등록 때 찍은 방향 사진 (비교 기준)', f'{enrolled}장'),
        ('평가용', '인증 시도 기록 (시도마다 첫 정면 점수 저장)', f'{len(records)}건'),
        ('평가용 · 본인 확인', '실제 인물을 등록자로 표시한 시도', f'{genuine}건'),
        ('평가용 · 타인 확인', '실제 인물을 미등록 타인으로 표시한 시도', f'{visitor}건'),
        ('평가용 · 미확인', '아직 실제 인물을 표시하지 않은 시도', f'{len(records)-genuine-visitor}건'),
        ('참고', '인증 통과 때 함께 저장된 관측 사진', f'{saved}장')))
    lines += ['', f'- 인증 시도 중 진단 모드로 기록된 것: {diagnostic}건',
              '- 등록 사진은 인증 시도 점수 계산의 기준으로만 쓰이고, 평가 건수에는 들어가지 않습니다.', '']
    return lines


def score_lists(records):
    """앱의 교차점 계산과 같은 규칙: 본인 = 확인된 등록자의 점수, 타인 = 그 사람을 뺀 최고 점수."""
    if not records:
        return [], [], 0
    revision = records[-1]['gallery_revision']   # 가장 최근 등록 구성의 시도만 사용
    genuine, impostor, older = [], [], 0
    for row in records:
        if not row['verified_at'] or not row['scores']:
            continue
        if row['gallery_revision'] != revision:
            older += 1
            continue
        name = row['verified_name']
        if row['verified_kind'] == 'registered' and name in row['scores']:
            genuine.append(row['scores'][name])
        others = [score for person, score in row['scores'].items() if person != name]
        if others:
            impostor.append(max(others))
    return genuine, impostor, older


def zones(scores, accept, floor):
    return (sum(score >= accept for score in scores), sum(floor <= score < accept for score in scores),
            sum(score < floor for score in scores))


def error_section(records, accept, floor):
    lines = ['## 3. 기준값별 오승인·오거부율 (첫 정면 유사도 기준)', '']
    genuine, impostor, older = score_lists(records)
    best = [max(row['scores'].values()) for row in records if row['scores']]
    if best:
        passed, password, failed = zones(best, accept, floor)
        lines += [f'- 점수가 기록된 시도 {len(best)}건의 최고 정면 점수: {accept:.2f} 이상 {passed}건 · '
                  f'{floor:.2f}~{accept:.2f} {password}건 · {floor:.2f} 미만 {failed}건']
    if not genuine and not impostor:
        lines += ['- 실제 인물을 표시한 시도가 없어 오승인·오거부율을 계산하지 않았습니다.',
                  "- '인증 시도 확인 · 유사도 교차점' 화면에서 시도마다 등록자 또는 미등록 타인을 표시한 뒤 다시 실행하세요.", '']
        return lines
    lines += [f'- 본인 비교 {len(genuine)}건, 타인 비교 {len(impostor)}건'
              + (f' (이전 등록 구성의 확인 기록 {older}건은 제외)' if older else ''), '']
    rows = []
    for threshold in sorted({*THRESHOLDS, accept, floor}):   # 현재 설정한 두 기준은 항상 표에 넣음
        far = sum(score >= threshold for score in impostor)
        frr = sum(score < threshold for score in genuine)
        mark = ' ← 통과 기준' if abs(threshold-accept) < 1e-9 else ' ← 비밀번호 기준' if abs(threshold-floor) < 1e-9 else ''
        rows.append((f'{threshold:.2f}{mark}', percent(far, len(impostor)), percent(frr, len(genuine))))
    lines += table(('정면 기준값', '오승인율 (타인이 기준 이상)', '오거부율 (본인이 기준 미만)'), rows)
    lines += ['', f'현재 설정(통과 {accept:.2f} / 비밀번호 {floor:.2f})에서의 분포', '']
    rows = []
    for label, scores in (('본인', genuine), ('타인', impostor)):
        passed, password, failed = zones(scores, accept, floor)
        rows.append((label, percent(passed, len(scores)), percent(password, len(scores)), percent(failed, len(scores))))
    lines += table(('실제 인물', '얼굴만으로 통과', '비밀번호 구간', '실패'), rows)
    lines += ['']
    if genuine and impostor:
        from auth_calibration import equal_error_threshold
        threshold, far, frr = equal_error_threshold(genuine, impostor)
        lines += [f'- 오승인율과 오거부율이 가장 가까운 기준(교차점): {threshold:.3f} (오승인 {far:.1%}, 오거부 {frr:.1%})']
    lines += ['- 정면 점수만 본 값입니다. 방향 사진 비교, 위조 방지, 비밀번호 결과는 포함하지 않습니다.',
              '- 표본이 적으면 비율이 크게 흔들립니다. 건수를 함께 적어 주세요.', '']
    return lines


def stats(values):
    values = [value for value in values if isinstance(value, (int, float))]
    if not values:
        return None
    return len(values), median(values), mean(values), max(values)


def timing_row(label, values, unit='ms'):
    result = stats(values)
    if result is None:
        return None
    count, middle, average, highest = result
    return label, count, f'{middle:.1f} {unit}', f'{average:.1f} {unit}', f'{highest:.1f} {unit}'


def read_diagnostics(folder):
    files = sorted(Path(folder).glob('auth-*.jsonl')) if Path(folder).is_dir() else []
    events = []
    for file in files:
        with file.open(encoding='utf-8') as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict):
                    events.append(row)
    return files, events


def timing_section(logs):
    lines = ['## 4. 단계별 처리 시간', '']
    files, events = read_diagnostics(Path(logs) / 'auth_diagnostics')
    frames = [row for row in events if row.get('event') == 'frame']
    by = lambda name: [row for row in events if row.get('event') == name]
    if not events:
        lines += ["- 진단 로그가 없습니다. '옵션 → 인식·기록 → 인증 10회 진단 시작'으로 기록한 뒤 다시 실행하세요."]
    else:
        standby = [row for row in frames if row.get('mode') == 'standby']
        active = [row for row in frames if row.get('mode') != 'standby']
        ends = by('attempt_end')
        rows = [timing_row('대기(얼굴 검출만) 프레임 처리', [row.get('processing_ms') for row in standby]),
                timing_row('인증 중 프레임 처리', [row.get('processing_ms') for row in active]),
                timing_row('카메라 한 장 읽기', [row.get('read_ms') for row in frames]),
                timing_row('Face Mesh 모델 불러오기', [row.get('ms') for row in by('mesh_load')]),
                timing_row('Face Mesh 추론 (사진 1장)', [row.get('ms') for row in by('mesh_inference')]),
                timing_row('방향 사진 1장 비교 (임베딩·Mesh·grid·3D 모델)',
                           [row.get('comparison_ms') for row in by('photo_accepted')]),
                timing_row('최종 DB 재확인·저장', [row.get('ms') for row in by('db_confirmation')]),
                timing_row('위조 방지 판정', [(row.get('timing') or {}).get('evaluation_ms') for row in by('anti_spoof')]),
                timing_row('인증 1회 전체 (성공)', [row.get('elapsed_ms', 0)/1000 for row in ends
                                              if row.get('outcome') == 'success'], '초'),
                timing_row('인증 1회 전체 (비밀번호 구간)', [row.get('elapsed_ms', 0)/1000 for row in ends
                                                   if row.get('outcome') == 'password'], '초'),
                timing_row('인증 1회 전체 (실패)', [row.get('elapsed_ms', 0)/1000 for row in ends
                                              if row.get('outcome') == 'failure'], '초')]
        lines += [f'- 진단 로그 {len(files)}개, 시도 {len(ends)}건 기준', '']
        lines += table(('단계', '측정 횟수', '중앙값', '평균', '최대'), [row for row in rows if row])
        sizes = {}
        for row in frames:
            if row.get('processing_size'):
                key = 'standby' if row.get('mode') == 'standby' else 'active'
                sizes.setdefault(key, set()).add('×'.join(str(value) for value in row['processing_size']))
        rates = {key: stats([row.get('observed_fps') for row in group if row.get('observed_fps')])
                 for key, group in (('standby', standby), ('active', active))}
        lines += ['']
        for key, label in (('standby', '대기'), ('active', '인증 중')):
            if rates[key]:
                lines += [f'- {label}: 처리 영상 {", ".join(sorted(sizes.get(key, []))) or "—"}, '
                          f'실제 처리 속도 중앙값 {rates[key][1]:.1f} FPS']
    log = Path(logs) / 'security_log.csv'
    if log.is_file():
        with open(log, newline='', encoding='utf-8-sig') as stream:
            entries = list(csv.DictReader(stream))
        durations = {}
        for row in entries:
            try:
                durations.setdefault(row['event'], []).append(float(row['auth_ms']))
            except (KeyError, TypeError, ValueError):
                continue
        rows = [timing_row(f'{event} 시점의 마지막 프레임 처리', values) for event, values in sorted(durations.items())]
        if any(rows):
            lines += ['', f'보안 로그({log.name}) 기준', '']
            lines += table(('단계', '측정 횟수', '중앙값', '평균', '최대'), [row for row in rows if row])
        counts = {}
        for row in entries:
            counts[row.get('event', '')] = counts.get(row.get('event', ''), 0) + 1
        if counts:
            lines += ['', '- 보안 로그 이벤트 수: ' + ', '.join(f'{event} {count}' for event, count in sorted(counts.items()))]
    lines += ['- 측정한 장치에서의 값입니다. 노트북과 라즈베리파이는 따로 재야 합니다.', '']
    return lines


def build_report(db=DEFAULT_DB, logs=DEFAULT_LOGS, hide_names=False):
    from pipeline import ACCEPT_THRESHOLD, PASSWORD_MARGIN
    accept, floor = ACCEPT_THRESHOLD, round(ACCEPT_THRESHOLD - PASSWORD_MARGIN, 6)
    with tempfile.TemporaryDirectory() as folder:
        connection = open_copy(db, folder)
        try:
            if not {'people', 'directional_samples', 'observations', 'face_grids', 'face_models'} <= tables(connection):
                raise RuntimeError(f'얼굴 등록 DB 형식이 아닙니다: {db}')
            shown = aliases(connection, hide_names)
            records = attempts(connection)
            lines = ['# 얼굴인식 출입 시스템 수치 정리', '', f'- DB: {Path(db).name}, 로그 폴더: {Path(logs).name}', '']
            lines += database_section(connection, shown)
            lines += split_section(connection, shown, records)
            lines += error_section(records, accept, floor)
        finally:
            connection.close()
    lines += timing_section(logs)
    return '\n'.join(lines).rstrip() + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description='등록 DB 스펙, 등록용/평가용 구분, 오승인·오거부율, 처리 시간을 정리')
    parser.add_argument('--db', type=Path, default=DEFAULT_DB, help='얼굴 DB 파일 (기본: stages/data/faces.sqlite3)')
    parser.add_argument('--logs', type=Path, default=DEFAULT_LOGS, help='로그 폴더 (기본: logs)')
    parser.add_argument('--out', type=Path, help='같은 내용을 저장할 파일 (예: report.md)')
    parser.add_argument('--hide-names', action='store_true', help='이름 대신 등록자1, 등록자2로 표시')
    args = parser.parse_args(argv)
    try:
        text = build_report(args.db, args.logs, args.hide_names)
        if args.out is not None:
            args.out.write_text(text, encoding='utf-8')
    except (RuntimeError, OSError, sqlite3.Error, ValueError) as exc:
        print(f'안내: {exc}', file=sys.stderr)
        return 1
    try:
        sys.stdout.reconfigure(encoding='utf-8')   # Windows 콘솔에서 한글·기호가 깨지지 않게
    except (AttributeError, ValueError):
        pass
    print(text, end='')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
