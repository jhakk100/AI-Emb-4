"""report.py: DB·로그를 읽기만 해서 스펙, 등록용/평가용 구분, 오승인·오거부율, 처리 시간을 정리."""

from contextlib import redirect_stderr, redirect_stdout
import csv
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'stages'))

import numpy as np

from auth_diagnostics import AuthDiagnostics
from database import initialize_database
import report
from test_secure_pipeline import profile


def embedding(score):
    vector = np.zeros(128, dtype=np.float32)
    vector[0], vector[1] = score, np.sqrt(1-score**2)
    return vector


class ReportTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.db = self.folder / 'data' / 'faces.sqlite3'
        self.logs = self.folder / 'logs'
        self.store = initialize_database(self.db)
        self.store.enroll_directional('owner', profile(embedding(1.)))

    def attempt(self, score, kind=None):
        calibration = self.store.calibration
        attempt = calibration.begin('test', .6)
        if score is not None:
            calibration.record_scores(attempt, embedding(score))
        calibration.finish(attempt, 'rejected', 'test')
        if kind:
            calibration.review(attempt.id, kind, 'owner' if kind == 'registered' else None)

    def labelled(self):
        for score in (.80, .72, .55, .45):   # 기준값과 정확히 같은 점수는 피함(부동소수점 오차)
            self.attempt(score, 'registered')
        for score in (.30, .52, .62):
            self.attempt(score, 'visitor')
        self.attempt(.90)        # 실제 인물을 표시하지 않은 시도
        self.attempt(None)       # 정면 점수가 없는 시도

    def test_database_spec_and_split_without_labels_or_logs(self):
        self.attempt(.65)
        text = report.build_report(self.db, self.logs)
        self.assertIn('| owner | 12 | 정면 3 · 좌 3 · 우 3 · 위 3 | 20×20 |', text)
        self.assertIn('등록 인원: 1명, 등록 사진 합계: 12장', text)
        self.assertIn('촬영 영상 크기: 640×480', text)
        self.assertIn('임베딩 차원: 128', text)
        self.assertIn('Face Mesh 점 개수: 468', text)
        self.assertIn('방향별 대표 grid: 4개, 통합 3D 모델: 1개', text)
        self.assertIn('| 등록용 | 사용자 등록 때 찍은 방향 사진 (비교 기준) | 12장 |', text)
        self.assertIn('| 평가용 · 미확인 | 아직 실제 인물을 표시하지 않은 시도 | 1건 |', text)
        self.assertIn('0.60 이상 1건 · 0.50~0.60 0건 · 0.50 미만 0건', text)
        self.assertIn('오승인·오거부율을 계산하지 않았습니다', text)
        self.assertIn('진단 로그가 없습니다', text)

    def test_error_rates_per_threshold_and_three_zones(self):
        self.labelled()
        text = report.build_report(self.db, self.logs)
        self.assertIn('본인 비교 4건, 타인 비교 3건', text)
        self.assertIn('| 0.60 ← 통과 기준 | 33.3% (1/3) | 50.0% (2/4) |', text)
        self.assertIn('| 0.50 ← 비밀번호 기준 | 66.7% (2/3) | 25.0% (1/4) |', text)
        self.assertIn('| 0.40 | 66.7% (2/3) | 0.0% (0/4) |', text)
        self.assertIn('| 0.70 | 0.0% (0/3) | 50.0% (2/4) |', text)
        self.assertIn('| 본인 | 50.0% (2/4) | 25.0% (1/4) | 25.0% (1/4) |', text)
        self.assertIn('| 타인 | 33.3% (1/3) | 33.3% (1/3) | 33.3% (1/3) |', text)
        self.assertIn('| 평가용 · 본인 확인 | 실제 인물을 등록자로 표시한 시도 | 4건 |', text)
        self.assertIn('| 평가용 · 타인 확인 | 실제 인물을 미등록 타인으로 표시한 시도 | 3건 |', text)
        self.assertIn('| 평가용 · 미확인 | 아직 실제 인물을 표시하지 않은 시도 | 2건 |', text)
        self.assertIn('교차점', text)

    def test_changed_front_settings_appear_in_the_table(self):
        import pipeline
        self.labelled()
        with patch.object(pipeline, 'ACCEPT_THRESHOLD', .75), patch.object(pipeline, 'PASSWORD_MARGIN', .22):
            text = report.build_report(self.db, self.logs)
        self.assertIn('| 0.75 ← 통과 기준 | 0.0% (0/3) | 75.0% (3/4) |', text)
        self.assertIn('| 0.53 ← 비밀번호 기준 | 33.3% (1/3) | 25.0% (1/4) |', text)
        self.assertIn('현재 설정(통과 0.75 / 비밀번호 0.53)', text)
        self.assertIn('| 본인 | 25.0% (1/4) | 50.0% (2/4) | 25.0% (1/4) |', text)

    def test_reenrollment_keeps_only_the_current_gallery_scores(self):
        self.labelled()
        self.store.enroll_directional('owner', profile(embedding(1.)))
        self.attempt(.75, 'registered')
        text = report.build_report(self.db, self.logs)
        self.assertIn('본인 비교 1건, 타인 비교 0건 (이전 등록 구성의 확인 기록 7건은 제외)', text)

    def test_timing_from_diagnostics_and_security_log(self):
        diagnostics = AuthDiagnostics(self.logs / 'auth_diagnostics')
        self.assertTrue(diagnostics.begin())
        for mode, cost, size in (('standby', 4., (320, 180)), ('standby', 6., (320, 180)), ('active', 40., (640, 480))):
            diagnostics.write('frame', mode=mode, processing_ms=cost, read_ms=2., observed_fps=5., processing_size=size)
        diagnostics.write('mesh_inference', ms=30., passed=True)
        diagnostics.write('photo_accepted', comparison_ms=12.)
        diagnostics.write('db_confirmation', ms=8., passed=True)
        diagnostics.write('anti_spoof', timing={'evaluation_ms': 3.})
        diagnostics.finish('password', 'test')
        with open(self.logs / 'security_log.csv', 'w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.writer(stream)
            writer.writerow(['time', 'event', 'user_id', 'score', 'retry', 'auth_ms', 'snapshot', 'note'])
            writer.writerow(['2026-12-04 10:00:00', 'PASSWORD_PROMPT', 'owner', '0.550', 0, '', '', ''])
            writer.writerow(['2026-12-04 10:00:05', 'AUTH_SUCCESS', 'owner', '0.550', 0, '20.0', '', 'password ok'])
        text = report.build_report(self.db, self.logs)
        self.assertIn('진단 로그 1개, 시도 1건 기준', text)
        self.assertIn('| 대기(얼굴 검출만) 프레임 처리 | 2 | 5.0 ms | 5.0 ms | 6.0 ms |', text)
        self.assertIn('| 인증 중 프레임 처리 | 1 | 40.0 ms | 40.0 ms | 40.0 ms |', text)
        self.assertIn('| Face Mesh 추론 (사진 1장) | 1 | 30.0 ms |', text)
        self.assertIn('| 위조 방지 판정 | 1 | 3.0 ms |', text)
        self.assertIn('인증 1회 전체 (비밀번호 구간)', text)
        self.assertIn('대기: 처리 영상 320×180', text)
        self.assertIn('| AUTH_SUCCESS 시점의 마지막 프레임 처리 | 1 | 20.0 ms |', text)
        self.assertIn('AUTH_SUCCESS 1, PASSWORD_PROMPT 1', text)

    def test_reading_never_changes_the_database_or_its_folder(self):
        self.labelled()
        before = {path.name: path.read_bytes() for path in self.db.parent.iterdir()}
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(report.main(['--db', str(self.db), '--logs', str(self.logs), '--hide-names',
                                          '--out', str(self.folder / 'report.md')]), 0)
        self.assertEqual({path.name: path.read_bytes() for path in self.db.parent.iterdir()}, before)
        self.assertIn('등록자1', output.getvalue())
        self.assertNotIn('owner', output.getvalue())
        self.assertEqual((self.folder / 'report.md').read_text(encoding='utf-8'), output.getvalue())
        self.assertFalse(self.logs.exists())

    def test_missing_or_wrong_database_is_reported(self):
        with redirect_stderr(StringIO()) as errors:
            self.assertEqual(report.main(['--db', str(self.folder / 'none.sqlite3')]), 1)
            (self.folder / 'empty.sqlite3').write_bytes(b'')
            self.assertEqual(report.main(['--db', str(self.folder / 'empty.sqlite3')]), 1)
        self.assertIn('DB 파일이 없습니다', errors.getvalue())
        self.assertIn('얼굴 등록 DB 형식이 아닙니다', errors.getvalue())


if __name__ == '__main__':
    unittest.main()
