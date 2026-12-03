"""Spoof-test evidence, policy and reporting regressions."""

from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'stages'))

from anti_spoof import CHECKS, SpoofAttempt, SpoofSettings, SpoofThresholds, blocking_checks, write_spoof_result
from minifasnet import MODELS
from spoof_report import read_reports, summarize


class SpoofEvidenceTests(unittest.TestCase):
    def test_ensemble_uses_both_models_on_same_front_frame_and_reports_single(self):
        model = Mock(prepare_ms={})
        model.predict.return_value = {name: dict(probabilities=probs, reason=None, processing_ms=ms)
                                     for (name, _, _), probs, ms in zip(MODELS, ([.05, .9, .05], [.9, .04, .06]), (2., 4.))}
        attempt = SpoofAttempt(SpoofSettings(), model, 5)
        frame = np.zeros((480, 640, 3), np.uint8)
        frame[:, :, 1] = 177
        attempt.capture_front(frame, (240, 140, 160, 190), confirmed=True)
        mini = attempt.evaluate()['checks']['minifasnet']
        self.assertAlmostEqual(mini['single']['score'], .1)
        self.assertAlmostEqual(mini['ensemble']['score'], .53)
        self.assertEqual(mini['ensemble']['processing_ms'], 6.)
        for blob in model.predict.call_args.args[0].values():
            self.assertEqual(blob.shape, (1, 3, 80, 80))
            self.assertTrue(np.all(blob[0, 1] == 177))  # BGR pixels are not normalized.
        self.assertIs(attempt.evaluate(), attempt.report)
        model.predict.assert_called_once()

        tuned = replace(attempt.settings, minifasnet='block', thresholds=SpoofThresholds(minifasnet=(.07, .5)))
        attempt = SpoofAttempt(tuned, model, 5)
        attempt.capture_front(frame, (240, 140, 160, 190))
        report = attempt.evaluate()
        check = report['checks']['minifasnet']
        self.assertEqual(check['single']['verdict'], 'weak')
        self.assertEqual(check['ensemble']['verdict'], 'suspect')
        self.assertEqual(check['thresholds'], {'weak': .07, 'suspect': .5})
        self.assertEqual(report['blocking_checks'], ['minifasnet'])

    def test_stationary_and_short_tracks_do_not_supply_blocking_evidence(self):
        frame = np.full((216, 384, 3), 127, np.uint8)
        box = (137, 61, 90, 109)
        for frame_count, reason in ((3, 'too_few_frames'), (6, 'too_few_moving_pairs')):
            attempt = SpoofAttempt(SpoofSettings('off', 'block', 'block', 'block'), None, 5)
            attempt.set_neutral(frame, box, 0.)
            for i in range(1, frame_count):
                attempt.observe(frame, box, i*.2, 0, 'right')
            report = attempt.evaluate()
            self.assertEqual(report['blocking_checks'], [])
            for check in ('planarity', 'background', 'border'):
                self.assertEqual(report['checks'][check]['verdict'], 'inconclusive')
                self.assertEqual(report['checks'][check]['reason'], reason)
            turn, = report['motion']['turns']
            self.assertEqual((turn['sampled_frames'], turn['observed_fps']), (frame_count, 5.))

    def test_tracks_moving_foreground_against_static_background_at_five_fps(self):
        rng = np.random.default_rng(5)
        shape = (230, 384)
        background = cv2.GaussianBlur(rng.integers(40, 160, shape, dtype=np.uint8), (3, 3), 0)
        panel = cv2.GaussianBlur(rng.integers(70, 220, (160, 152), dtype=np.uint8), (3, 3), 0)
        cv2.rectangle(panel, (0, 0), (151, 159), 250, 3)
        attempt = SpoofAttempt(SpoofSettings(minifasnet='off'), None, 5)
        for i in range(7):
            x = 88+i*5
            image = background.copy()
            image[38:198, x:x+152] = panel
            frame = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            box = (x+37, 73, 78, 88)
            if i == 0:
                attempt.set_neutral(frame, box, 0.)
            else:
                attempt.observe(frame, box, i*.2, 0, 'left')
        attempt.capture_direction('left', frame, box, 1.2)
        report = attempt.evaluate()
        turn, = report['motion']['turns']
        self.assertTrue(turn['completed'])
        self.assertEqual((turn['sampled_frames'], turn['observed_fps']), (7, 5.))
        self.assertGreaterEqual(turn['usable_pairs']['background'], 2)
        self.assertGreater(report['checks']['planarity']['score'], .9)
        self.assertGreater(report['checks']['background']['score'], .55)
        self.assertGreater(report['checks']['border']['score'], .70)
        self.assertFalse(report['blocking_checks'])

        for limits, reason in (({'motion_min_frames': 8}, 'too_few_frames'),
                               ({'motion_min_pairs': 7}, 'too_few_moving_pairs')):
            stricter = SpoofAttempt(replace(attempt.settings, **limits), None, 5)
            stricter.turns = attempt.turns
            report = stricter.evaluate()
            for name in ('planarity', 'background', 'border'):
                self.assertEqual(report['checks'][name]['reason'], reason)
                self.assertEqual(report['checks'][name]['verdict'], 'inconclusive')

    def test_border_needs_another_armed_signal(self):
        evidence = {name: {'verdict': 'clear'} for name in CHECKS}
        evidence['border']['verdict'] = 'suspect'
        evidence['planarity']['verdict'] = 'weak'
        self.assertEqual(blocking_checks(evidence, {'border'}), [])
        self.assertEqual(blocking_checks(evidence, {'planarity'}), [])
        self.assertEqual(blocking_checks(evidence, {'planarity', 'border'}), ['planarity', 'border'])

    def test_report_counts_only_additional_rejections_of_baseline_passes(self):
        result = SpoofAttempt(SpoofSettings(label='phone_photo'), None, 5).evaluate()
        result.update(camera_size=(1280, 720), effective_outcome='rejected', hypothetical_blocking_checks=['planarity'])
        with tempfile.TemporaryDirectory() as folder:
            for outcome in ('accepted', 'rejected', 'interrupted'):
                write_spoof_result(result | {'baseline_outcome': outcome}, folder)
            older_setup = {key: value for key, value in result['setup'].items() if key != 'thresholds'}
            write_spoof_result(result | {'baseline_outcome': 'rejected', 'setup': older_setup}, folder)
            lines = '\n'.join(summarize(read_reports((Path(folder),))))
        self.assertIn('휴대폰 정지 사진', lines)
        self.assertIn('기존 통과 1/3 · 중단·오류 1 · 추가 탐지 실제 1, 측정한 검사 전부 차단 시 1', lines)
        self.assertIn('정면 시작 구간 없는 시도 4/4', lines)
