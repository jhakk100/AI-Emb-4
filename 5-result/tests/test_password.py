"""비밀번호 2차 인증: 정면 유사도 구간 판정, 해시 저장, 입력 창, 5단계 연결과 로그."""

from contextlib import redirect_stderr, redirect_stdout
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
from queue import Queue
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'stages'))

import numpy as np

from anti_spoof import SpoofSettings
from auth_calibration import MIN_CONFIRMED
from auth_diagnostics import AuthDiagnostics
from capture_control import STANDBY_PROFILE, CaptureProfile
from database import initialize_database
from face_core import DEFAULT_THRESHOLD, Face
from guided_capture import GuidedCapture, GuidedSettings
from liveness import Pose
from minifasnet import MODELS
import password_store
from password_store import PasswordError, save_password, verify_password
import pipeline as pipeline_module
from pipeline import (ACCEPT_THRESHOLD, PASSWORD_MARGIN, PASSWORD_REASON, FacePipeline, FrameResult,
                      load_front_thresholds)
from standby import FaceWatcher, GateSettings
from stage5_cycle import stage5
from test_pose_defaults import CalibratedGridFlowTests
from test_secure_pipeline import ANGLES, BOX, detection, landmarks, profile

try:
    import tkinter as tk
except ModuleNotFoundError:   # 화면 없는 파이썬: 창 테스트만 건너뜀
    tk = None


def embedding(score):
    """등록 임베딩(첫 축)과 코사인 유사도가 score인 단위 벡터."""
    vector = np.zeros(128, dtype=np.float32)
    vector[0], vector[1] = score, np.sqrt(1-score**2)
    return vector


class FrontScoreZoneTests(unittest.TestCase):
    """대기 화면 후보 선택(store.match) 경로: 0.6 이상 통과 / 0.5~0.6 비밀번호 / 0.5 미만 실패."""
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = initialize_database(Path(folder.name) / 'faces.sqlite3')
        self.store.enroll_directional('owner', profile(embedding(1.)))

    def attempt(self, score, **options):
        engine = Mock()
        engine.detect.return_value = np.array([detection()])
        engine.analyze.return_value = [Face(BOX, embedding(score), 100)]
        mesh = Mock()
        mesh.observe.return_value = Pose(0, 0, 0, BOX, landmarks())
        state = SimpleNamespace(now=0., pose=Pose(0, 0, 0, BOX))
        pipeline = FacePipeline(engine, FaceWatcher(GateSettings(hold_seconds=0)), self.store, mesh=mesh,
                                start_in_standby=False, pose_estimator=lambda row, size: state.pose, **options)
        self.addCleanup(pipeline.close)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        with patch('pipeline.GuidedCapture', side_effect=lambda purpose, settings, now:
                   GuidedCapture(purpose, settings, now, directions=('left', 'up'))):
            for _ in range(200):
                target = pipeline.challenge.target if pipeline.challenge else 'front'
                state.now += .15
                yaw, pitch = ANGLES[target or 'front']
                state.pose = Pose(yaw, pitch, 0, BOX)
                with patch('pipeline.monotonic', return_value=state.now), \
                        patch('standby.time.monotonic', return_value=state.now):
                    result = pipeline.process(frame)
                if pipeline.terminal:
                    return pipeline, result
        self.fail('인증 시도가 끝나지 않았습니다.')

    def test_fixed_limits_keep_the_directional_default(self):
        self.assertEqual(ACCEPT_THRESHOLD, .60)
        self.assertEqual(round(ACCEPT_THRESHOLD-PASSWORD_MARGIN, 6), .50)
        self.assertEqual(DEFAULT_THRESHOLD, .45)

    def test_settings_file_holds_the_defaults_and_rejects_bad_values(self):
        shipped = json.loads((ROOT / 'stages' / 'front_threshold.json').read_text(encoding='utf-8'))
        self.assertEqual(shipped, {'accept_threshold': .60, 'password_margin': .10})
        self.assertEqual(load_front_thresholds(), (.60, .10))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'front_threshold.json'
            self.assertEqual(load_front_thresholds(path), (.60, .10))   # 파일이 없으면 기본값
            path.write_text('{"accept_threshold": 0.9, "password_margin": 0.2}', encoding='utf-8')
            self.assertEqual(load_front_thresholds(path), (.9, .2))
            path.write_text('{"accept_threshold": 1, "password_margin": 0}', encoding='utf-8')
            self.assertEqual(load_front_thresholds(path), (1., 0.))
            for bad in ('', '[]', '{}', '{"accept_threshold": 0.6}', '{"accept_threshold": "0.6", "password_margin": 0.1}',
                        '{"accept_threshold": 0, "password_margin": 0}', '{"accept_threshold": 1.2, "password_margin": 0.1}',
                        '{"accept_threshold": 0.6, "password_margin": -0.1}', '{"accept_threshold": 0.6, "password_margin": 0.7}',
                        '{"accept_threshold": true, "password_margin": 0.1}', '{"accept_threshold": NaN, "password_margin": 0.1}'):
                with self.subTest(text=bad):
                    path.write_text(bad, encoding='utf-8')
                    with self.assertRaises(RuntimeError):
                        load_front_thresholds(path)

    def test_changed_settings_move_the_three_zones(self):
        with patch.object(pipeline_module, 'ACCEPT_THRESHOLD', .90), patch.object(pipeline_module, 'PASSWORD_MARGIN', .20):
            for score, expected in ((.95, 'accepted'), (.75, 'password'), (.65, 'rejected')):
                with self.subTest(score=score):
                    _, result = self.attempt(score)
                    actual = ('accepted' if result.authenticated_name else
                              'password' if result.password_required else 'rejected')
                    self.assertEqual(actual, expected, result.status)
                    self.assertAlmostEqual(result.front_threshold, .90)
                    self.assertAlmostEqual(result.password_threshold, .70)
            row = self.store.calibration.recent_attempts()[0]
            self.assertAlmostEqual(row['threshold'], .90)

    def test_zero_margin_turns_the_password_step_off(self):
        with patch.object(pipeline_module, 'PASSWORD_MARGIN', 0.):
            _, result = self.attempt(.61)
            self.assertEqual(result.authenticated_name, 'owner')
            _, result = self.attempt(.59)
            self.assertFalse(result.password_required)
            self.assertIsNone(result.authenticated_name)

    def test_score_at_or_above_accept_opens_without_password(self):
        pipeline, result = self.attempt(.65)
        self.assertEqual(result.authenticated_name, 'owner', result.status)
        self.assertFalse(result.password_required)
        self.assertIsNone(result.password_candidate)
        self.assertAlmostEqual(result.front_score, .65, places=5)
        self.assertAlmostEqual(result.front_threshold, .60)
        self.assertAlmostEqual(result.password_threshold, .50)
        self.assertEqual(pipeline.threshold, .45)   # 방향 사진 비교 기준은 그대로
        self.assertEqual(self.store.count_observations(), 2)

    def test_gray_zone_requires_password_and_does_not_name_or_save_the_person(self):
        pipeline, result = self.attempt(.55)
        self.assertTrue(result.password_required, result.status)
        self.assertIsNone(result.authenticated_name)
        self.assertEqual(result.password_candidate, 'owner')
        self.assertTrue(result.authentication_attempted and result.liveness_passed)
        self.assertAlmostEqual(result.front_score, .55, places=5)
        self.assertIn('비밀번호', result.status)
        self.assertEqual(self.store.count_observations(), 0)
        row = self.store.calibration.recent_attempts()[0]
        self.assertEqual((row['outcome'], row['reason'], row['matched_name']), ('rejected', PASSWORD_REASON, 'owner'))
        self.assertAlmostEqual(row['threshold'], .60)

    def test_score_below_password_limit_fails_without_password(self):
        pipeline, result = self.attempt(.45)
        self.assertTrue(result.authentication_attempted)
        self.assertIsNone(result.authenticated_name)
        self.assertFalse(result.password_required)
        self.assertIsNone(result.password_candidate)
        self.assertAlmostEqual(result.match_score, .45, places=5)
        self.assertEqual(self.store.count_observations(), 0)

    def test_limits_at_the_exact_boundaries(self):
        for score, expected in ((.61, 'accepted'), (.59, 'password'), (.51, 'password'), (.49, 'rejected')):
            with self.subTest(score=score):
                _, result = self.attempt(score)
                actual = ('accepted' if result.authenticated_name else
                          'password' if result.password_required else 'rejected')
                self.assertEqual(actual, expected, result.status)

    def test_slider_threshold_does_not_move_the_front_limits(self):
        pipeline, result = self.attempt(.55, threshold=.30)
        self.assertTrue(result.password_required)
        self.assertAlmostEqual(result.front_threshold, .60)

    def test_eer_threshold_moves_both_limits(self):
        calibration = self.store.calibration
        for score, kind in ((.62, 'registered'), (.42, 'visitor')):
            for _ in range(MIN_CONFIRMED):
                attempt = calibration.begin('test', ACCEPT_THRESHOLD, diagnostic=True)
                calibration.record_scores(attempt, embedding(score))
                calibration.finish(attempt, 'rejected', 'test')
                calibration.review(attempt.id, kind, 'owner' if kind == 'registered' else None)
        self.assertAlmostEqual(calibration.status()['threshold'], .52)
        pipeline, result = self.attempt(.47)
        self.assertAlmostEqual(result.front_threshold, .52)
        self.assertAlmostEqual(result.password_threshold, .42)
        self.assertTrue(result.password_required, result.status)
        _, result = self.attempt(.55)
        self.assertEqual(result.authenticated_name, 'owner', result.status)
        _, result = self.attempt(.40)
        self.assertFalse(result.password_required)
        self.assertIsNone(result.authenticated_name)
        calibration.set_enabled(False)   # 자동 적용을 끄면 다시 0.6 / 0.5 고정
        _, result = self.attempt(.55)
        self.assertTrue(result.password_required)
        self.assertAlmostEqual(result.front_threshold, .60)


class MeshFrontZoneTests(unittest.TestCase):
    """수동 12장 등록자의 정면 Mesh 비교 경로(_start_mesh_auth)에도 같은 기준이 적용되는지."""
    def setUp(self):
        log = patch('pipeline.write_spoof_result')   # 끝나지 않은 시도를 닫을 때도 실제 로그 폴더에 쓰지 않게
        log.start()
        self.addCleanup(log.stop)
        self.flow = CalibratedGridFlowTests('test_manual_grid_templates_rebuild_on_reopen_without_angles')
        self.flow.setUp()
        self.addCleanup(self.flow.doCleanups)
        self.flow.enroll()

    def attempt(self, score, steps=400, **options):
        flow = self.flow
        flow.engine.analyze.return_value = [Face(flow.box, embedding(score), 100)]
        flow.angles = flow.centers['front'].copy()
        mesh = Mock()
        mesh.observe.side_effect = lambda *args: flow.mesh_pose(flow.angles)
        auth = FacePipeline(flow.engine, store=flow.store, mesh=mesh, start_in_standby=False, **options)
        self.addCleanup(auth.close)
        with patch('pipeline.GuidedCapture', side_effect=lambda purpose, settings, now, **kwargs:
                   GuidedCapture(purpose, settings, now, directions=('left', 'up'), **kwargs)):
            for _ in range(steps):
                result = flow.advance(auth)
                if auth.terminal:
                    break
        return auth, result

    def test_three_zones_on_the_mesh_path(self):
        _, result = self.attempt(.65)
        self.assertEqual(result.authenticated_name, 'owner', result.status)
        self.assertAlmostEqual(result.front_score, .65, places=5)
        self.assertFalse(result.password_required)
        saved = self.flow.store.count_observations()
        self.assertEqual(saved, 2)

        _, result = self.attempt(.55)
        self.assertTrue(result.password_required, result.status)
        self.assertIsNone(result.authenticated_name)
        self.assertEqual(result.password_candidate, 'owner')
        self.assertAlmostEqual(result.front_score, .55, places=5)
        self.assertEqual(self.flow.store.count_observations(), saved)

        auth, result = self.attempt(.45, steps=20)
        self.assertFalse(auth.terminal)     # 정면에서 걸러져 방향 지시까지 가지 않음
        self.assertIsNone(auth.challenge)
        self.assertIn('정면 유사도가 현재 기준보다 낮습니다', result.status)
        auth, result = self.attempt(.45, steps=2000)   # 계속 낮으면 시간 초과로 실패
        self.assertTrue(auth.terminal and result.authentication_attempted)
        self.assertFalse(result.password_required)
        self.assertIsNone(result.authenticated_name)
        self.assertIn('정면 유사도가 현재 기준보다 낮습니다', result.status)

    def test_gray_zone_face_turned_away_is_asked_to_face_front_not_called_low_similarity(self):
        flow = self.flow
        flow.engine.analyze.return_value = [Face(flow.box, embedding(.55), 100)]
        flow.angles = flow.centers['left'].copy()
        mesh = Mock()
        mesh.observe.side_effect = lambda *args: flow.mesh_pose(flow.angles)
        auth = FacePipeline(flow.engine, store=flow.store, mesh=mesh, start_in_standby=False)
        self.addCleanup(auth.close)
        for _ in range(3):
            flow.now += .2
            with patch('pipeline.monotonic', return_value=flow.now), \
                    patch('standby.time.monotonic', return_value=flow.now):
                auth.process(flow.frame)
        self.assertIsNone(auth.challenge)
        self.assertEqual(auth.front_check_status, '정면 Mesh를 확인 중입니다. 카메라를 정면으로 봐주세요.')

    def test_spoof_block_in_gray_zone_fails_without_password(self):
        model = Mock(prepare_ms={})
        model.predict.return_value = {name: dict(probabilities=[.9, .04, .06], reason=None, processing_ms=1.)
                                     for name, _, _ in MODELS}
        blocking = SpoofSettings(minifasnet='block', planarity='off', background='off', border='off')
        _, result = self.attempt(.55, spoof_settings=blocking, spoof_model=model)
        self.assertTrue(result.authentication_attempted)
        self.assertFalse(result.password_required)
        self.assertIsNone(result.password_candidate)
        self.assertIsNone(result.authenticated_name)
        self.assertIn('위조 방지', result.status)
        self.assertEqual(result.spoof_summary['blocking_checks'], ['minifasnet'])

        recording = SpoofSettings(minifasnet='record', planarity='off', background='off', border='off')
        _, result = self.attempt(.55, spoof_settings=recording, spoof_model=model)
        self.assertTrue(result.password_required, result.status)   # 기록만 모드는 차단하지 않음


class PasswordStoreTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'password.json'

    def test_no_file_means_nobody_has_a_password_and_nothing_is_created(self):
        self.assertFalse(verify_password('owner', '1234', self.path))
        self.assertFalse(verify_password('owner', '0000', self.path))
        self.assertFalse(password_store.has_password('owner', self.path))
        self.assertEqual(password_store.password_names(self.path), [])
        self.assertFalse(password_store.delete_password('owner', self.path))
        self.assertFalse(self.path.exists())   # 기본 비밀번호를 만들지 않음
        self.assertFalse(hasattr(password_store, 'DEFAULT_PASSWORD'))

    def test_each_person_opens_only_with_their_own_password(self):
        save_password('홍길동', '2580', self.path)
        save_password('team', '1357', self.path)
        self.assertTrue(verify_password('홍길동', '2580', self.path))
        self.assertTrue(verify_password('team', '1357', self.path))
        self.assertFalse(verify_password('홍길동', '1357', self.path))   # 남의 번호로는 통과할 수 없음
        self.assertFalse(verify_password('team', '2580', self.path))
        self.assertFalse(verify_password('guest', '2580', self.path))    # 정하지 않은 사람은 어떤 번호로도 실패
        self.assertFalse(verify_password('guest', '1234', self.path))
        self.assertFalse(verify_password(None, '2580', self.path))
        text = self.path.read_text(encoding='utf-8')
        record = json.loads(text)
        self.assertNotIn('2580', text)
        self.assertNotIn('1357', text)
        self.assertEqual(set(record), {'algorithm', 'iterations', 'users'})
        self.assertEqual(set(record['users']), {'홍길동', 'team'})
        self.assertEqual(len(bytes.fromhex(record['users']['team']['hash'])), 32)
        self.assertTrue(password_store.has_password('홍길동', self.path))
        self.assertFalse(password_store.has_password('guest', self.path))
        self.assertEqual(password_store.password_names(self.path), ['team', '홍길동'])

    def test_changing_and_deleting_one_person_leaves_the_others(self):
        save_password('owner', '2580', self.path)
        save_password('team', '1357', self.path)
        first = json.loads(self.path.read_text(encoding='utf-8'))['users']['owner']
        save_password('owner', '2580', self.path)   # 같은 번호를 다시 저장해도 salt가 달라짐
        self.assertNotEqual(first, json.loads(self.path.read_text(encoding='utf-8'))['users']['owner'])
        save_password('owner', '2468', self.path)
        self.assertFalse(verify_password('owner', '2580', self.path))
        self.assertTrue(verify_password('owner', '2468', self.path))
        self.assertTrue(verify_password('team', '1357', self.path))
        self.assertTrue(password_store.delete_password('owner', self.path))
        self.assertFalse(password_store.delete_password('owner', self.path))
        self.assertFalse(verify_password('owner', '2468', self.path))
        self.assertTrue(verify_password('team', '1357', self.path))

    def test_only_exactly_four_digits_and_a_real_name_are_accepted(self):
        self.assertEqual((password_store.MIN_LENGTH, password_store.MAX_LENGTH), (4, 4))
        save_password('owner', '2580', self.path)
        for bad in ('', '123', '12345', '12345678', '12a4', '12 4', '１２３４', None, 1234):
            with self.subTest(password=bad):
                self.assertFalse(verify_password('owner', bad, self.path))
                with self.assertRaises(PasswordError):
                    save_password('owner', bad, self.path)
        for bad in ('', ' ', None, 7):
            with self.subTest(name=bad), self.assertRaises(PasswordError):
                save_password(bad, '1234', self.path)
        self.assertTrue(verify_password('owner', '2580', self.path))

    def test_shared_password_left_in_an_older_file_no_longer_opens_anything(self):
        salt = bytes(16)
        shared = hashlib.pbkdf2_hmac('sha256', b'1234', salt, 200_000).hex()
        self.path.write_text(json.dumps({'algorithm': 'pbkdf2_sha256', 'iterations': 200_000,
                                         'salt': salt.hex(), 'hash': shared}), encoding='utf-8')
        self.assertFalse(verify_password('owner', '1234', self.path))
        self.assertFalse(password_store.has_password('owner', self.path))
        save_password('owner', '2580', self.path)
        self.assertTrue(verify_password('owner', '2580', self.path))
        self.assertFalse(verify_password('owner', '1234', self.path))
        self.assertEqual(set(json.loads(self.path.read_text(encoding='utf-8'))), {'algorithm', 'iterations', 'users'})

    def test_command_line_sets_lists_and_deletes(self):
        answers = iter(['2580', '2580', '1357', '1358'])
        with patch.object(password_store, 'PASSWORD_PATH', self.path), \
                patch('password_store.getpass.getpass', side_effect=lambda prompt: next(answers)), \
                redirect_stdout(StringIO()) as output, redirect_stderr(StringIO()) as errors:
            self.assertEqual(password_store.main(['--list']), 0)
            self.assertEqual(password_store.main(['--name', 'owner']), 0)
            self.assertEqual(password_store.main(['--name', 'team']), 1)   # 두 입력이 다름
            self.assertEqual(password_store.main([]), 1)                  # 이름 없이는 정할 수 없음
            self.assertEqual(password_store.main(['--delete']), 1)
            self.assertEqual(password_store.main(['--list']), 0)
            self.assertTrue(verify_password('owner', '2580', self.path))
            self.assertEqual(password_store.main(['--name', 'owner', '--delete']), 0)
            self.assertEqual(password_store.main(['--name', 'owner', '--delete']), 0)
        self.assertIn('두 입력이 서로 다릅니다', errors.getvalue())
        self.assertIn('--name', errors.getvalue())
        self.assertIn('비밀번호를 정한 등록자가 없습니다', output.getvalue())
        self.assertIn('정해 둔 비밀번호가 없습니다', output.getvalue())
        self.assertNotIn('2580', output.getvalue() + errors.getvalue())
        self.assertFalse(password_store.has_password('owner', self.path))
        self.assertFalse(password_store.has_password('team', self.path))

    def test_damaged_file_fails_closed(self):
        for text in ('', '{}', '[]', '{"algorithm":"pbkdf2_sha256","iterations":1,"users":{}}',
                     '{"algorithm":"plain","password":"1234"}',
                     '{"algorithm":"pbkdf2_sha256","iterations":200000,"users":[]}',
                     '{"algorithm":"pbkdf2_sha256","iterations":200000,"users":{"owner":{"salt":"00"}}}'):
            with self.subTest(text=text):
                self.path.write_text(text, encoding='utf-8')
                for call in (lambda: verify_password('owner', '1234', self.path),
                             lambda: password_store.has_password('owner', self.path),
                             lambda: save_password('owner', '1234', self.path)):
                    with self.assertRaises(PasswordError):
                        call()

    def test_password_file_is_not_uploaded(self):
        self.assertIn('password.json', (ROOT / '.gitignore').read_text(encoding='utf-8').splitlines())
        self.assertFalse((ROOT / 'password.json').exists(), '테스트가 실제 비밀번호 파일을 만들면 안 됩니다.')


class Stage5PasswordLogTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.settings = dict(stage5.SET5, log_path=Path(folder.name) / 'security_log.csv', enable_voice=False,
                             unlock_seconds=.5, snapshot_on_success=False, snapshot_on_fail=False)
        self.handler = stage5.ResultHandler(settings=self.settings)
        self.addCleanup(self.handler.close)

    def rows(self):
        with open(self.settings['log_path'], newline='', encoding='utf-8-sig') as stream:
            return list(csv.DictReader(stream))

    def test_password_events_keep_the_existing_columns(self):
        self.handler.log_password('PASSWORD_PROMPT', 'owner', .5432, note='front 0.543')
        self.handler.log_password('PASSWORD_OK', 'owner', .5432)
        self.handler.log_password('PASSWORD_FAIL', 'owner', .5432, note='mismatch')
        self.handler.log_password('PASSWORD_TIMEOUT', 'owner', .5432, note='timeout')
        rows = self.rows()
        self.assertEqual(list(rows[0]), stage5.LOG_FIELDS)
        self.assertEqual([row['event'] for row in rows], list(stage5.PASSWORD_EVENTS))
        self.assertTrue(all(row['user_id'] == 'owner' and row['score'] == '0.543' for row in rows))
        with self.assertRaises(RuntimeError):
            self.handler.log_password('PASSWORD_SKIP', 'owner', .5)

    def test_timeout_setting_has_default_and_range(self):
        self.assertEqual(stage5.SET5['password_timeout'], 15.)
        data = json.loads((ROOT / 'set5.json').read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'set5.json'
            data.pop('password_timeout')
            path.write_text(json.dumps(data), encoding='utf-8')
            self.assertEqual(stage5.load_set5(path)['password_timeout'], 15.)
            path.write_text(json.dumps(data | {'password_timeout': 1}), encoding='utf-8')
            with self.assertRaises(RuntimeError):
                stage5.load_set5(path)

    def test_wrong_password_counts_as_one_failure_and_third_failure_waits_for_button(self):
        self.handler._beep = lambda seconds: None
        self.handler.settings['manual_timeout'] = 1.
        with patch.object(self.handler.cancel_event, 'wait', side_effect=lambda seconds: None):
            first = self.handler.handle(stage5.from_stage4((None, .55)))
            second = self.handler.handle(stage5.from_stage4((None, .55)))
        self.assertEqual((first, second), (stage5.Action.RETRY, stage5.Action.RETRY))
        self.assertEqual(self.handler.fail_count, 2)
        opened = self.handler.handle(stage5.from_stage4(('owner', .55)))
        self.assertEqual(opened, stage5.Action.OPENED)
        self.assertEqual(self.handler.fail_count, 0)


class ConsolePasswordTests(unittest.TestCase):
    def setUp(self):
        import integrate
        self.integrate = integrate
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'password.json'
        save_password('owner', '2580', self.path)
        self.handler = Mock(settings={'password_timeout': 15.})
        self.result = FrameResult([], True, 'test', 0, 0, 0, 1, 0, authentication_attempted=True,
                                  liveness_passed=True, password_required=True, password_candidate='owner',
                                  front_score=.55)

    def confirm(self, answer):
        console = Mock()
        console.ask.return_value = answer
        self.console = console
        with patch('integrate.verify_password', side_effect=lambda name, text: verify_password(name, text, self.path)), \
                patch('integrate.has_password', side_effect=lambda name: password_store.has_password(name, self.path)), \
                redirect_stderr(StringIO()):
            return self.integrate.confirm_password(self.handler, self.result, console)

    def events(self):
        return [call.args[0] for call in self.handler.log_password.call_args_list]

    def test_correct_password_returns_the_candidate(self):
        name, note = self.confirm(('entered', '2580'))
        self.assertEqual(name, 'owner')
        self.assertIn('password ok', note)
        self.assertEqual(self.events(), ['PASSWORD_PROMPT', 'PASSWORD_OK'])

    def test_another_persons_password_does_not_open(self):
        save_password('team', '1357', self.path)
        self.assertIsNone(self.confirm(('entered', '1357'))[0])
        self.assertEqual(self.confirm(('entered', '2580'))[0], 'owner')
        self.assertEqual(self.events(), ['PASSWORD_PROMPT', 'PASSWORD_FAIL', 'PASSWORD_PROMPT', 'PASSWORD_OK'])

    def test_candidate_without_a_password_fails_without_being_asked(self):
        password_store.delete_password('owner', self.path)
        name, note = self.confirm(('entered', '1234'))
        self.assertIsNone(name)
        self.assertEqual(note, 'password no password')
        self.console.ask.assert_not_called()
        self.assertEqual(self.events(), ['PASSWORD_FAIL'])
        self.assertEqual(self.handler.log_password.call_args.kwargs['note'], 'no password')
        self.path.write_text('{}', encoding='utf-8')     # 읽을 수 없는 파일도 묻지 않고 실패
        self.handler.log_password.reset_mock()
        self.assertEqual(self.confirm(('entered', '2580')), (None, 'password password file error'))
        self.assertEqual(self.events(), ['PASSWORD_FAIL'])

    def test_wrong_cancelled_and_late_answers_return_no_name(self):
        for answer, event in ((('entered', '0000'), 'PASSWORD_FAIL'), (('cancel', ''), 'PASSWORD_FAIL'),
                              (('timeout', ''), 'PASSWORD_TIMEOUT')):
            with self.subTest(answer=answer):
                self.handler.log_password.reset_mock()
                name, note = self.confirm(answer)
                self.assertIsNone(name)
                self.assertEqual(self.events(), ['PASSWORD_PROMPT', event])

    def test_result_without_liveness_or_candidate_is_refused(self):
        for change in ({'liveness_passed': False}, {'password_candidate': None}, {'front_score': None},
                       {'authenticated_name': 'owner'}):
            with self.subTest(change=change):
                saved = {key: getattr(self.result, key) for key in change}
                for key, value in change.items():
                    setattr(self.result, key, value)
                with self.assertRaises(RuntimeError):
                    self.confirm(('entered', '2580'))
                for key, value in saved.items():
                    setattr(self.result, key, value)

    def run_once(self, answer):
        import pipeline as pipeline_module
        from capture_control import frame_delay
        stages = Mock(threshold=.45, pipeline_module=pipeline_module)
        stages.capture_control.frame_delay = frame_delay
        stages.database.get_users.return_value = ['owner']
        pipeline = Mock(profile=STANDBY_PROFILE)
        pipeline.process.return_value = self.result
        stages.new_pipeline.return_value = pipeline
        camera = Mock()
        camera.read.return_value = np.zeros((1080, 1920, 3), np.uint8)
        handler = Mock(settings={'password_timeout': 15.}, led=None)
        handler.handle.return_value = self.integrate.stage5.Action.OPENED   # integrate는 5단계 모듈을 따로 불러옴
        console = Mock()
        console.ask.return_value = answer
        args = SimpleNamespace(threshold=None, camera=0, no_flip=False, show=False, once=True, no_gpio=True,
                               no_voice=True, departure=1.)
        with patch('integrate.Stages', return_value=stages), patch('integrate.Camera', return_value=camera), \
                patch('integrate.stage5.ResultHandler', return_value=handler), \
                patch('integrate.ConsoleInput', return_value=console), \
                patch('integrate.has_password', side_effect=lambda name: password_store.has_password(name, self.path)), \
                patch('integrate.verify_password', side_effect=lambda name, text: verify_password(name, text, self.path)), \
                redirect_stderr(StringIO()), patch('builtins.print'):
            self.integrate.cmd_run(args)
        handler.handle.assert_called_once()
        return handler.handle.call_args.args[0]

    def test_console_run_passes_the_name_to_stage5_only_after_the_right_password(self):
        status = self.integrate.stage5.AuthStatus
        auth = self.run_once(('entered', '2580'))
        self.assertEqual((auth.status, auth.user_id, auth.score), (status.SUCCESS, 'owner', .55))
        self.assertIn('password ok', auth.message)
        auth = self.run_once(('entered', '1234'))
        self.assertEqual((auth.status, auth.user_id, auth.score), (status.FAIL, 'unknown', .55))
        self.assertEqual(auth.message, 'password mismatch')
        auth = self.run_once(('timeout', ''))
        self.assertEqual((auth.status, auth.message), (status.FAIL, 'password timeout'))

    def test_console_input_reads_a_line_times_out_and_treats_end_of_input_as_cancel(self):
        release = threading.Event()

        def blocked():
            release.wait(5)
            return
            yield

        def typed(line):   # 질문이 나온 뒤에 친 입력
            time.sleep(.2)
            yield line
            release.wait(5)

        with redirect_stderr(StringIO()):
            with patch('integrate.sys.stdin', typed('2580\n')):
                self.assertEqual(self.integrate.ConsoleInput().ask('?', 2), ('entered', '2580'))
            with patch('integrate.sys.stdin', typed('\n')):
                self.assertEqual(self.integrate.ConsoleInput().ask('?', 2), ('cancel', ''))
            with patch('integrate.sys.stdin', iter(['2580\n'])):   # 질문 전에 미리 친 입력은 쓰지 않음
                console = self.integrate.ConsoleInput()
                console.thread = threading.Thread(target=console._read)
                console.thread.start()
                console.thread.join()
                self.assertEqual(console.ask('?', 2), ('cancel', ''))
            with patch('integrate.sys.stdin', iter([])):
                console = self.integrate.ConsoleInput()
                self.assertEqual(console.ask('?', 2), ('cancel', ''))
                self.assertEqual(console.ask('?', 2), ('cancel', ''))
            with patch('integrate.sys.stdin', blocked()):
                started = time.monotonic()
                self.assertEqual(self.integrate.ConsoleInput().ask('?', .2), ('timeout', ''))
                self.assertLess(time.monotonic()-started, 2)
        release.set()


@unittest.skipIf(tk is None, 'tkinter가 없는 파이썬')
class DiagnosticPasswordTests(unittest.TestCase):
    def test_diagnostic_attempt_records_the_password_zone_without_a_prompt(self):
        import app
        with tempfile.TemporaryDirectory() as directory:
            diagnostics = AuthDiagnostics(directory)
            worker = app.CameraWorker(0, Queue(maxsize=1), Queue(), Queue(maxsize=1))
            worker.commands.put(('diagnostic_start', ('authenticate', 1, diagnostics)))
            capture = Mock()
            capture.read.return_value = True, np.zeros((1080, 1920, 3), np.uint8)
            capture.get.return_value = 30
            pipeline = Mock(profile=STANDBY_PROFILE, threshold=.45)
            pipeline.active = SimpleNamespace(settings=GuidedSettings(), gate_settings=GateSettings(), auth_trace=None)
            terminal = FrameResult([], True, '정면 유사도 0.55 · 비밀번호를 입력하세요', 0, 0, 0, 1, 0,
                                   authentication_attempted=True, liveness_passed=True, password_required=True,
                                   password_candidate='owner', front_score=.55)
            pipeline.process.return_value = terminal

            def wait(delay):
                if diagnostics.completed:
                    worker.stop_event.set()

            with patch('app.ensure_models', return_value=('d', 'r')), patch('app.FaceEngine'), \
                    patch('app.CameraSession', return_value=pipeline), patch('app.open_camera', return_value=capture), \
                    patch.object(worker.stop_event, 'wait', side_effect=wait):
                worker.run()
            entries = [json.loads(line) for line in diagnostics.path.read_text(encoding='utf-8').splitlines()]
            self.assertTrue(terminal.diagnostic_only)
            self.assertEqual([entry['outcome'] for entry in entries if entry['event'] == 'attempt_end'], ['password'])


@unittest.skipIf(tk is None, 'tkinter가 없는 파이썬')
class PasswordWindowTests(unittest.TestCase):
    def setUp(self):
        import app
        self.app = app
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f'GUI 세션이 없는 환경: {exc}')
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        self.path = Path(self.temp.name) / 'password.json'
        save_password('owner', '2580', self.path)
        for name, function in (('verify_password', verify_password), ('has_password', password_store.has_password),
                               ('save_password', save_password), ('delete_password', password_store.delete_password)):
            patcher = patch(f'app.{name}', side_effect=lambda *args, function=function, **options:
                            function(*args, self.path, **options))
            patcher.start()
            self.addCleanup(patcher.stop)
        self.door = Mock(phase='waiting', completed=False, processing=False, settings={'password_timeout': 15.})
        self.door.advance.return_value = None
        self.door.start.return_value = True
        store = initialize_database(Path(self.temp.name) / 'test.sqlite3')
        with patch('app.Stage5Cycle', return_value=self.door):
            self.ui = app.FaceApp(self.root, store=store, use_gpio=False, enable_voice=False)
        self.root.update_idletasks()
        self.ui.worker = Mock()
        self.ui.worker.stop_event = threading.Event()
        self.ui.worker.commands = Queue()
        self.ui.worker.pause_event = threading.Event()
        self.ui.store.people = {'owner': {}}
        self.ui.tabs.select(0)
        self.frame = np.zeros((180, 320, 3), dtype=np.uint8)

    def telemetry(self, **changes):
        fields = dict(authentication_attempted=True, liveness_passed=True, password_required=True,
                      password_candidate='owner', front_score=.55, match_score=.52, front_threshold=.6,
                      password_threshold=.5, session_id=self.ui.session_id)
        result = FrameResult([], True, '정면 유사도 0.55 · 비밀번호를 입력하세요', 0, 0, 0, 1, 0, **(fields | changes))
        result.process_ms = 12.
        return result

    def show(self, **changes):
        self.ui._handle_frame(self.frame, [], 1., 5., 'password', True, 0, self.telemetry(**changes))
        self.root.update_idletasks()
        return self.ui.password_prompt.dialog if self.ui.password_prompt else None

    def events(self):
        return [call.args[0] for call in self.door.handler.log_password.call_args_list]

    def test_gray_zone_shows_the_keypad_and_does_not_start_stage5_yet(self):
        dialog = self.show()
        self.assertIsNotNone(dialog)
        self.assertTrue(dialog.window.winfo_exists())
        self.door.start.assert_not_called()
        self.assertTrue(self.ui.worker.pause_event.is_set())
        self.assertEqual(self.events(), ['PASSWORD_PROMPT'])
        self.assertEqual(self.door.handler.log_password.call_args.args[1:3], ('owner', .55))
        self.assertIn('비밀번호', self.ui.status.get())
        self.ui._update_led()
        self.assertEqual(self.ui.indicators.led_text.get().split('·')[-1].strip(), '비밀번호 입력 대기')
        buttons = [child.cget('text') for child in dialog.window.winfo_children()[0].winfo_children()[3].winfo_children()]
        self.assertEqual(buttons, ['1', '2', '3', '4', '5', '6', '7', '8', '9', '지우기', '0', '확인'])

    def test_input_is_masked_limited_and_erasable(self):
        dialog = self.show()
        for digit in '258011111':   # 4자리까지만 들어감
            dialog.press(digit)
        self.assertEqual((dialog.digits, dialog.masked.get()), ('2580', '****'))
        dialog._key(SimpleNamespace(keysym='BackSpace', char='\x08'))
        self.assertEqual(dialog.digits, '258')
        dialog._key(SimpleNamespace(keysym='0', char='0'))
        dialog._key(SimpleNamespace(keysym='a', char='a'))
        self.assertEqual(dialog.digits, '2580')
        dialog._key(SimpleNamespace(keysym='Return', char='\r'))
        self.assertEqual(self.door.start.call_args.args[1], 'owner')

    def test_correct_password_opens_as_the_candidate(self):
        dialog = self.show()
        for digit in '2580':
            dialog.press(digit)
        dialog.submit()
        self.assertFalse(dialog.window.winfo_exists())
        self.assertIsNone(self.ui.password_prompt)
        self.door.start.assert_called_once()
        self.assertEqual(self.door.start.call_args.args[1:3], ('owner', .55))
        self.assertIs(self.door.start.call_args.kwargs['frame'], self.frame)
        self.assertIn('password ok', self.door.start.call_args.kwargs['message'])
        self.assertEqual(self.events(), ['PASSWORD_PROMPT', 'PASSWORD_OK'])
        self.assertEqual(self.ui.door_message.get(), '문이 열렸습니다.')
        self.assertIn('비밀번호 확인', self.ui.status.get())

    def test_only_the_candidates_own_password_opens(self):
        save_password('team', '1357', self.path)
        dialog = self.show()
        for digit in '1357':          # 다른 등록자의 비밀번호
            dialog.press(digit)
        dialog.submit()
        self.assertIsNone(self.door.start.call_args.args[1])
        dialog = self.show(password_candidate='team')
        for digit in '1357':
            dialog.press(digit)
        dialog.submit()
        self.assertEqual(self.door.start.call_args.args[1], 'team')

    def test_candidate_without_a_password_fails_without_a_window(self):
        self.assertIsNone(self.show(password_candidate='guest'))
        self.assertIsNone(self.ui.password_prompt)
        self.door.start.assert_called_once()
        self.assertIsNone(self.door.start.call_args.args[1])
        self.assertEqual(self.door.start.call_args.args[2], .55)
        self.assertEqual(self.door.start.call_args.kwargs['message'], 'password no password')
        self.assertEqual(self.events(), ['PASSWORD_FAIL'])
        self.assertEqual(self.door.handler.log_password.call_args.args[1], 'guest')
        self.assertEqual(self.door.handler.log_password.call_args.kwargs['note'], 'no password')
        self.assertIn('등록자 비밀번호가 없어', self.ui.status.get())
        self.assertEqual(self.ui.door_message.get(), '인증 실패')
        self.assertTrue(self.ui.worker.pause_event.is_set())

    def enter(self, dialog, digits):
        for digit in digits:
            dialog.press(digit)
        dialog.submit()

    def test_finished_enrollment_asks_for_a_password_entered_twice(self):
        self.ui.enrollment = SimpleNamespace(name='new', samples=[], error=None, completed=False, direction=None)
        telemetry = FrameResult([], False, 'done', 0, 0, 0, 1, 0, purpose='enroll', power_mode='enrollment',
                                processing_size=(1920, 1080), enrollment_completed='new', enrollment_count=12,
                                session_id=self.ui.session_id)
        self.ui._handle_enrollment_frame(np.zeros((1080, 1920, 3), np.uint8), 1., 20., telemetry)
        dialog = self.ui.new_password_dialog
        self.assertIsNotNone(dialog)
        self.assertEqual(dialog.name, 'new')
        self.door.start.assert_not_called()
        self.enter(dialog, '135')                 # 4자리가 아니면 넘어가지 않음
        self.assertIsNone(dialog.first)
        self.enter(dialog, '7')
        self.assertEqual((dialog.first, dialog.digits), ('1357', ''))
        self.enter(dialog, '1358')                # 두 번째가 다르면 처음부터
        self.assertIsNone(dialog.first)
        self.assertTrue(dialog.window.winfo_exists())
        self.assertFalse(password_store.has_password('new', self.path))
        self.enter(dialog, '1357')
        self.enter(dialog, '1357')
        self.assertFalse(dialog.window.winfo_exists())
        self.assertIsNone(self.ui.new_password_dialog)
        self.assertTrue(verify_password('new', '1357', self.path))
        self.assertFalse(verify_password('new', '2580', self.path))
        self.assertIn('저장', self.ui.status.get())

    def test_deciding_later_saves_nothing_and_says_what_happens(self):
        self.ui._ask_new_password('new')
        dialog = self.ui.new_password_dialog
        self.ui._ask_new_password('other')        # 창이 떠 있는 동안에는 새로 띄우지 않음
        self.assertIs(self.ui.new_password_dialog, dialog)
        self.enter(dialog, '1357')
        dialog.cancel()
        self.assertFalse(dialog.window.winfo_exists())
        self.assertFalse(password_store.has_password('new', self.path))
        self.assertIn('정하기 전에는 비밀번호 단계에서 실패', self.ui.status.get())
        self.ui._ask_new_password('owner')        # 이미 정한 사람이 닫으면 이전 번호 유지
        self.ui.new_password_dialog.cancel()
        self.assertTrue(verify_password('owner', '2580', self.path))
        self.assertIn('이전 번호를 그대로', self.ui.status.get())

    def test_button_sets_password_for_the_selected_person_and_delete_removes_it(self):
        self.ui.store.enroll_directional('owner', profile())
        self.ui._refresh_people()
        self.ui.set_person_password()             # 선택하지 않으면 창이 뜨지 않음
        self.assertIsNone(self.ui.new_password_dialog)
        self.ui.people.selection_set(0)
        self.ui.set_person_password()
        dialog = self.ui.new_password_dialog
        self.assertEqual(dialog.name, 'owner')
        self.enter(dialog, '2468')
        self.enter(dialog, '2468')
        self.assertTrue(verify_password('owner', '2468', self.path))
        self.assertFalse(verify_password('owner', '2580', self.path))
        self.ui.people.selection_set(0)
        with patch('app.messagebox.askyesno', return_value=True):
            self.ui.delete_person()
        self.assertNotIn('owner', self.ui.store.people)
        self.assertFalse(password_store.has_password('owner', self.path))

    def test_wrong_password_is_one_failed_attempt(self):
        dialog = self.show()
        for digit in '1234':
            dialog.press(digit)
        dialog.submit()
        self.door.start.assert_called_once()
        self.assertIsNone(self.door.start.call_args.args[1])
        self.assertEqual(self.door.start.call_args.args[2], .55)
        self.assertEqual(self.events(), ['PASSWORD_PROMPT', 'PASSWORD_FAIL'])
        self.assertEqual(self.ui.status.get(), '비밀번호 불일치')
        self.assertEqual(self.ui.door_message.get(), '인증 실패')

    def test_empty_confirm_is_ignored_and_cancel_or_close_fails(self):
        dialog = self.show()
        dialog.submit()
        self.assertTrue(dialog.window.winfo_exists())
        self.door.start.assert_not_called()
        dialog.cancel()
        self.assertIsNone(self.door.start.call_args.args[1])
        self.assertEqual(self.events(), ['PASSWORD_PROMPT', 'PASSWORD_FAIL'])
        self.assertEqual(self.door.handler.log_password.call_args.kwargs['note'], 'cancel')
        self.assertEqual(self.ui.status.get(), '비밀번호 입력 취소')

    def test_time_limit_closes_the_window_and_fails(self):
        dialog = self.show()
        for digit in '2580':   # 맞는 번호를 치다가 확인을 누르지 못한 경우에도 열리지 않음
            dialog.press(digit)
        with patch('password_dialog.time.monotonic', return_value=dialog.deadline + .1):
            dialog._tick()
        self.assertFalse(dialog.window.winfo_exists())
        self.assertIsNone(self.door.start.call_args.args[1])
        self.assertEqual(self.events(), ['PASSWORD_PROMPT', 'PASSWORD_TIMEOUT'])
        self.assertEqual(self.ui.status.get(), '비밀번호 입력 시간 초과')

    def test_unreadable_password_file_never_opens(self):
        dialog = self.show()
        self.path.write_text('{}', encoding='utf-8')
        for digit in '2580':
            dialog.press(digit)
        dialog.submit()
        self.assertIsNone(self.door.start.call_args.args[1])
        self.assertEqual(self.events(), ['PASSWORD_PROMPT', 'PASSWORD_FAIL'])

    def test_unreadable_password_file_before_the_prompt_fails_without_a_window(self):
        self.path.write_text('{}', encoding='utf-8')
        self.assertIsNone(self.show())
        self.assertIsNone(self.door.start.call_args.args[1])
        self.assertEqual(self.door.start.call_args.kwargs['message'], 'password password file error')
        self.assertEqual(self.events(), ['PASSWORD_FAIL'])
        self.assertIn('비밀번호 파일을 읽을 수 없습니다', self.ui.status.get())

    def test_diagnostic_other_tabs_and_missing_fields_show_no_window(self):
        self.assertIsNone(self.show(diagnostic_only=True))
        self.assertIn('비밀번호 구간', self.ui.door_message.get())
        self.ui.tabs.select(2)
        self.assertIsNone(self.show(session_id=self.ui.session_id))
        self.ui.tabs.select(0)
        self.door.start.assert_not_called()
        self.door.handler.log_password.assert_not_called()
        for change in ({'liveness_passed': False}, {'password_candidate': None}, {'front_score': None},
                       {'authenticated_name': 'owner'}):
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                self.show(session_id=self.ui.session_id, **change)
        self.assertIsNone(self.ui.password_prompt)
        self.door.start.assert_not_called()

    def test_plain_success_and_failure_still_skip_the_window(self):
        self.show(password_required=False, password_candidate=None, authenticated_name='owner', front_score=.7)
        self.assertIsNone(self.ui.password_prompt)
        self.assertEqual(self.door.start.call_args.args[1:3], ('owner', .52))
        self.door.start.reset_mock()
        self.show(password_required=False, password_candidate=None, liveness_passed=False, front_score=None,
                  match_score=.3)
        self.assertIsNone(self.ui.password_prompt)
        self.assertIsNone(self.door.start.call_args.args[1])
        self.door.handler.log_password.assert_not_called()

    def test_waiting_for_password_keeps_the_screen_and_blocks_camera_stop(self):
        dialog = self.show()
        self.ui.last_frame_at = time.monotonic() - 10
        with patch.object(self.ui, '_placeholder') as placeholder:
            self.ui._poll_once()
        placeholder.assert_not_called()
        self.ui.stop_camera()
        self.assertFalse(self.ui.worker.stop_event.is_set())
        self.ui.closing = True          # 종료 중 닫힌 창은 문을 열지도, 실패로 세지도 않음
        prompt, self.ui.password_prompt = self.ui.password_prompt, None
        dialog.close()
        self.ui.closing = False
        self.door.start.assert_not_called()

    def test_real_stage5_logs_prompt_result_and_door_action(self):
        log = Path(self.temp.name) / 'security_log.csv'
        with patch.dict(stage5.SET5, {'log_path': log, 'unlock_seconds': .5, 'enable_voice': False,
                                      'snapshot_on_success': False, 'snapshot_on_fail': False}):
            store = initialize_database(Path(self.temp.name) / 'real.sqlite3')
            ui = self.app.FaceApp(self.root, store=store, use_gpio=False, enable_voice=False)
        self.addCleanup(ui.door.close)
        ui.closing = True   # 이 테스트는 화면 갱신을 직접 호출
        ui.worker = Mock(stop_event=threading.Event(), commands=Queue(), pause_event=threading.Event())
        ui.store.people = {'owner': {}}
        ui.tabs.select(0)
        ui.closing = False
        for digits in ('0000', '2580'):
            ui._handle_frame(self.frame, [], 1., 5., 'password', True, 0, self.telemetry(session_id=ui.session_id))
            dialog = ui.password_prompt.dialog
            for digit in digits:
                dialog.press(digit)
            dialog.submit()
            deadline = time.monotonic() + 5
            while ui.door.phase != 'waiting' or ui.door.processing:
                self.assertLess(time.monotonic(), deadline)
                ui._advance_door()
                time.sleep(.02)
        ui.closing = True
        with open(log, newline='', encoding='utf-8-sig') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row['event'] for row in rows],
                         ['PASSWORD_PROMPT', 'PASSWORD_FAIL', 'AUTH_FAIL', 'PASSWORD_PROMPT', 'PASSWORD_OK', 'AUTH_SUCCESS'])
        self.assertEqual([row['user_id'] for row in rows], ['owner', 'owner', 'unknown', 'owner', 'owner', 'owner'])
        self.assertTrue(all(row['score'] == '0.550' for row in rows))
        self.assertEqual(rows[2]['retry'], '1')
        self.assertIn('password mismatch', rows[2]['note'])
        self.assertIn('password ok', rows[5]['note'])


if __name__ == '__main__':
    unittest.main()
