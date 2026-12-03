"""Bounded geometric and optical-flow observations during a prompted turn."""

from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np


MIN_FRAMES = 4
MIN_PAIRS = 2
MAX_FRAMES = 48
MAX_PAIRS_PER_TURN = 14
MIN_FACE_POINTS = 14
MIN_REGION_POINTS = 8


@dataclass
class MotionFrame:
    gray: np.ndarray
    box: tuple
    time: float

    @classmethod
    def from_frame(cls, frame, box, now):
        height, width = frame.shape[:2]
        scale = min(1., 384/max(height, width))
        if scale < 1.:
            frame = cv2.resize(frame, (round(width*scale), round(height*scale)), interpolation=cv2.INTER_AREA)
        scale_x, scale_y = frame.shape[1]/width, frame.shape[0]/height
        x, y, w, h = box
        return cls(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (x*scale_x, y*scale_y, w*scale_x, h*scale_y), now)


class Turn:
    def __init__(self, direction, anchor):
        self.direction = direction
        self.frames = [anchor]
        self.offered = 1
        self.last_time = anchor.time
        self.max_gap = 0.
        self.completed = False

    def add(self, frame, box, now):
        if now <= self.last_time:
            return
        self.offered += 1
        self.max_gap = max(self.max_gap, now-self.last_time)
        self.last_time = now
        if len(self.frames) < MAX_FRAMES and now-self.frames[-1].time >= .12:
            self.frames.append(MotionFrame.from_frame(frame, box, now))

    def coverage(self):
        offer_span = self.last_time-self.frames[0].time
        sample_span = self.frames[-1].time-self.frames[0].time
        return dict(direction=self.direction, completed=self.completed, frames_seen=self.offered,
                    sampled_frames=len(self.frames), sample_limit_reached=len(self.frames) == MAX_FRAMES,
                    observed_fps=round((self.offered-1)/offer_span, 2) if offer_span else None,
                    sampled_fps=round((len(self.frames)-1)/sample_span, 2) if sample_span else None,
                    max_input_gap_ms=round(self.max_gap*1000, 2), duration_ms=round(offer_span*1000, 2))


def _features(image, box, include_background):
    x, y, w, h = box
    center = (round(x+w/2), round(y+h/2))
    masks = [np.zeros(image.shape, np.uint8) for _ in range(3)]
    for mask, scale in zip(masks, (.40, .91)):
        cv2.ellipse(mask, center, (max(1, round(w*scale)), max(1, round(h*scale))), 0, 0, 360, 255, -1)
    face = cv2.goodFeaturesToTrack(image, maxCorners=70, qualityLevel=.009, minDistance=4, mask=masks[0])
    if not include_background:
        return face, None, None
    outside_face = np.zeros(image.shape, np.uint8)
    cv2.ellipse(outside_face, center, (max(1, round(w*.56)), max(1, round(h*.57))), 0, 0, 360, 255, -1)
    masks[1] = cv2.bitwise_and(masks[1], cv2.bitwise_not(outside_face))
    cv2.rectangle(masks[2], (round(center[0]-1.25*w), round(center[1]-1.25*h)),
                  (round(center[0]+1.25*w), round(center[1]+1.25*h)), 255, -1)
    masks[2] = cv2.bitwise_not(masks[2])
    near, far = (cv2.goodFeaturesToTrack(image, maxCorners=45, qualityLevel=.009, minDistance=4, mask=mask)
                 for mask in masks[1:])
    return face, near, far


def _track(first, second, include_background):
    features = _features(first.gray, first.box, include_background)
    groups = [(i, points) for i, points in enumerate(features) if points is not None]
    empty = (np.empty((0, 2), np.float32), np.empty((0, 2), np.float32))
    if not groups:
        return (empty, empty, empty)
    original = np.concatenate([points for _, points in groups])
    labels = np.repeat([i for i, _ in groups], [len(points) for _, points in groups])
    moved, status, _ = cv2.calcOpticalFlowPyrLK(first.gray, second.gray, original, None, winSize=(19, 19), maxLevel=3)
    if moved is None:
        return (empty, empty, empty)
    recovered, reverse, _ = cv2.calcOpticalFlowPyrLK(second.gray, first.gray, moved, None, winSize=(19, 19), maxLevel=3)
    if recovered is None:
        return (empty, empty, empty)
    original, moved, recovered = (p.reshape(-1, 2) for p in (original, moved, recovered))
    valid = ((status.ravel() == 1) & (reverse.ravel() == 1)
             & (np.linalg.norm(recovered-original, axis=1) <= 1.35) & np.isfinite(moved).all(axis=1))
    return tuple((original[valid & (labels == i)], moved[valid & (labels == i)]) for i in range(3))


def _project(matrix, points):
    return cv2.perspectiveTransform(points.reshape(-1, 1, 2), matrix).reshape(-1, 2)


def _planarity(first, points):
    original, moved = points
    width, height = first.box[2:]
    if len(original) < MIN_FACE_POINTS or min(width, height) < 24:
        return None, None, 'too_few_face_features'
    if np.any(np.ptp(original, axis=0) < np.array([width, height])*.30):
        return None, None, 'face_features_not_spread'
    tolerance = max(1.25, width*.019)
    matrix, _ = cv2.findHomography(original, moved, cv2.RANSAC, tolerance, maxIters=300)
    if matrix is None or not np.isfinite(matrix).all():
        return None, None, 'homography_unavailable'
    residual = np.linalg.norm(_project(matrix, original)-moved, axis=1)
    fraction = float(np.mean(residual <= tolerance))
    return (fraction, float(np.median(residual)/width)), matrix, None


def _background(flow, matrix, tolerance):
    face, near, far = flow
    if min(len(near[0]), len(far[0])) < MIN_REGION_POINTS:
        return None, 'too_few_background_features'
    shifts = [np.median(moved-before, axis=0) for before, moved in flow]
    near_fraction, far_fraction = (float(np.mean(np.linalg.norm(_project(matrix, before)-moved, axis=1) <= tolerance))
                                   for before, moved in (near, far))
    relative = float(np.linalg.norm(shifts[0]-shifts[2]))
    if relative <= tolerance or near_fraction >= .65 and far_fraction >= .65:
        return None, 'face_not_separable_from_global_motion'
    return dict(score=near_fraction*(1-far_fraction), face_shift_px=float(np.linalg.norm(shifts[0])),
                near_shift_px=float(np.linalg.norm(shifts[1])), far_shift_px=float(np.linalg.norm(shifts[2])),
                face_far_relative_px=relative, near_coupling=near_fraction, far_coupling=far_fraction), None


def _rectangle(frame):
    x, y, w, h = frame.box
    height, width = frame.gray.shape
    left, top = max(0, int(x-w)), max(0, int(y-h))
    right, bottom = min(width, int(x+2*w)), min(height, int(y+2*h))
    patch = frame.gray[top:bottom, left:right]
    if patch.size < 400:
        return None
    edges = cv2.Canny(cv2.GaussianBlur(patch, (3, 3), 0), 45, 120)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for contour in contours:
        area = cv2.contourArea(contour)
        if not 1.18*w*h <= area <= 7*w*h:
            continue
        quad = cv2.approxPolyDP(contour, .028*cv2.arcLength(contour, True), True)
        if len(quad) != 4 or not cv2.isContourConvex(quad):
            continue
        corners = quad.reshape(4, 2).astype(np.float32) + np.array([left, top], dtype=np.float32)
        face_points = ((x+.12*w, y+.12*h), (x+.88*w, y+.12*h), (x+.12*w, y+.88*h), (x+.88*w, y+.88*h))
        if any(cv2.pointPolygonTest(corners, point, False) < 0 for point in face_points):
            continue
        if best is None or area < best[0]:
            best = area, corners
    return None if best is None else best[1]


def _border_score(first, second, matrix, rectangles):
    for frame in (first, second):
        if frame.time not in rectangles:
            rectangles[frame.time] = _rectangle(frame)
    a, b = rectangles[first.time], rectangles[second.time]
    if a is None or b is None:
        return 0.
    predicted = _project(matrix, a)
    errors = np.linalg.norm(predicted[:, None, :]-b[None, :, :], axis=2)
    if len(set(errors.argmin(axis=1))) != 4:
        return 0.
    return float(np.clip(1 - np.mean(errors.min(axis=1))/max(5., first.box[2]*.22), 0, 1))


def analyze_turns(turns, enabled, *, min_frames=MIN_FRAMES):
    scores = {name: [] for name in enabled}
    times = {name: 0. for name in enabled}
    shared_ms = 0.
    coverage, pairs_log = [], []
    for turn in turns:
        entry = turn.coverage() | dict(candidate_pairs=0, moving_pairs=0,
                                       usable_pairs={name: 0 for name in enabled})
        coverage.append(entry)
        if len(turn.frames) < min_frames:
            continue
        rectangles = {}
        indices = np.unique(np.linspace(1, len(turn.frames)-1, min(MAX_PAIRS_PER_TURN, len(turn.frames)-1), dtype=int))
        for j in indices:
            second = turn.frames[j]
            candidates = [item for item in turn.frames[:j] if .17 <= second.time-item.time <= .72]
            if not candidates:
                continue
            first = min(candidates, key=lambda item: abs(second.time-item.time-.42))
            entry['candidate_pairs'] += 1
            info = dict(direction=turn.direction, gap_ms=round((second.time-first.time)*1000, 2))
            pairs_log.append(info)
            started = perf_counter()
            try:
                flow = _track(first, second, 'background' in enabled)
            except cv2.error:
                info['reason'] = 'optical_flow_failed'
                continue
            finally:
                shared_ms += (perf_counter()-started)*1000
            info['tracked_points'] = dict(zip(('face', 'near', 'far'), (len(points[0]) for points in flow)))
            face = flow[0]
            if not len(face[0]):
                info['reason'] = 'too_few_face_features'
                continue
            displacement = float(np.median(np.linalg.norm(face[1]-face[0], axis=1)))
            info['face_motion_px'] = displacement
            if displacement < max(1.6, first.box[2]*.028):
                info['reason'] = 'too_little_motion'
                continue
            entry['moving_pairs'] += 1
            started = perf_counter()
            try:
                planar, matrix, reason = _planarity(first, face)
            except cv2.error:
                info['reason'] = 'homography_unavailable'
                continue
            finally:
                elapsed = (perf_counter()-started)*1000
                if 'planarity' in enabled:
                    times['planarity'] += elapsed
                else:
                    shared_ms += elapsed
            if planar is None:
                info['reason'] = reason
                continue
            if 'planarity' in enabled:
                ratio, residual = planar
                scores['planarity'].append(ratio)
                entry['usable_pairs']['planarity'] += 1
                info['planarity'] = dict(inlier_ratio=ratio, median_residual_over_face_width=residual)
            if 'background' in enabled:
                started = perf_counter()
                try:
                    measures, reason = _background(flow, matrix, max(1.7, first.box[2]*.032))
                    if measures is not None:
                        scores['background'].append(measures['score'])
                        entry['usable_pairs']['background'] += 1
                        info['background'] = measures
                    else:
                        info['background_reason'] = reason
                except cv2.error:
                    info['background_reason'] = 'background_projection_failed'
                finally:
                    times['background'] += (perf_counter()-started)*1000
            if 'border' in enabled:
                started = perf_counter()
                try:
                    score = _border_score(first, second, matrix, rectangles)
                    scores['border'].append(score)
                    entry['usable_pairs']['border'] += 1
                    info['border'] = score
                except cv2.error:
                    info['border_reason'] = 'border_detection_failed'
                finally:
                    times['border'] += (perf_counter()-started)*1000
    return scores, times, shared_ms, coverage, pairs_log
