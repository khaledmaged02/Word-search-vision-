"""Track a solved grid with optical flow and a robust homography."""
import cv2 as cv
import numpy as np


class GridTracker:
    def __init__(self, gray, corners, scale):
        self.scale = np.diag([*scale, 1.0])
        self.unscale = np.diag([1 / scale[0], 1 / scale[1], 1.0])
        self.corners = np.float32(corners / np.asarray(scale))
        self.area = cv.contourArea(self.corners)
        mask = np.zeros_like(gray)
        cv.fillConvexPoly(mask, np.rint(self.corners).astype(np.int32), 255)
        self.points = cv.goodFeaturesToTrack(gray, 160, .01, 4, mask=mask)
        self.anchors = self.points
        self.initial_points = self.points
        self.initial_gray = gray
        self.refresh_delay = 0
        self.previous = gray
        self.error = 0.
        self.smoothed = self.corners.copy()
        self.displacement = 0.
        self.raw_motion = np.eye(3)

    @staticmethod
    def _normalize(gray):
        light = np.maximum(cv.blur(gray, (19, 19)), 24)
        return cv.divide(gray, light, scale=145)

    def advance(self, gray):
        """Return the mapping from the solved frame, or None after losing lock."""
        if gray.shape != self.previous.shape or self.points is None or len(self.points) < 12:
            return None
        old = self.previous
        motion = self._advance(gray, old, gray)
        if motion is not None:
            return motion
        # Local illumination normalization can recover LK after a cast shadow.
        if cv.mean(cv.absdiff(old, gray))[0] > 6.:
            return self._advance(gray, self._normalize(old), self._normalize(gray))
        return None

    def _advance(self, gray, previous, current):
        points, forward, _ = cv.calcOpticalFlowPyrLK(previous, current, self.points, None)
        if points is None:
            return None
        back, backward, _ = cv.calcOpticalFlowPyrLK(current, previous, points, None)
        if back is None:
            return None
        stable = (forward.ravel() == 1) & (backward.ravel() == 1)
        stable &= np.linalg.norm((back - self.points).reshape(-1, 2), axis=1) < 1.25
        anchors, points = self.anchors[stable], points[stable]
        if len(points) < 12:
            return None
        motion, mask = cv.findHomography(anchors, points, cv.RANSAC, 2.0)
        if motion is None:
            return None
        inliers = mask.ravel().astype(bool)
        anchors, points = anchors[inliers], points[inliers]
        # A moving hand can supply a second motion. Require strong spatial
        # support and a low residual even when some features follow the hand.
        if len(points) < 12 or inliers.mean() < (.52 if len(points) >= 40 else .65):
            return None
        if cv.contourArea(cv.convexHull(anchors)) < .18 * self.area:
            return None
        projected = cv.perspectiveTransform(anchors, motion)
        self.error = float(np.sqrt(np.mean(np.sum((projected - points)**2, axis=2))))
        if self.error > 1.15:
            return None
        corners = cv.perspectiveTransform(self.corners[None], motion)[0]
        area = cv.contourArea(corners)
        height, width = gray.shape
        outside = (corners < -4) | (corners > (width + 3, height + 3))
        if (not cv.isContourConvex(corners) or not .36 < area / self.area < 2.75
                or outside.any()):
            return None
        # Restore original corners as the hand moves away. Match each
        # candidate to its initial patch, starting from the current pose.
        self.refresh_delay = max(0, self.refresh_delay-1)
        if len(points) < .60*len(self.initial_points) and not self.refresh_delay:
            self.refresh_delay = 8
            guess = cv.perspectiveTransform(self.initial_points, motion)
            restored, status, errors = cv.calcOpticalFlowPyrLK(
                self.initial_gray, gray, self.initial_points, guess.copy(),
                flags=cv.OPTFLOW_USE_INITIAL_FLOW, maxLevel=1)
            if restored is not None:
                distance = np.linalg.norm((restored-guess).reshape(-1, 2), axis=1)
                good = (status.ravel() != 0) & (distance < 1.25) & (errors.ravel() < 16)
                if good.sum() > len(points):
                    anchors, points = self.initial_points[good], restored[good]
        self.raw_motion = self.scale @ motion @ self.unscale
        self.anchors, self.points, self.previous = anchors, points, gray
        self.displacement = float(np.linalg.norm(corners-self.smoothed, axis=1).max())
        # Damp subpixel jitter, follow larger intentional movement immediately.
        alpha = min(1., .32 + .3*self.displacement)
        self.smoothed += alpha*(corners-self.smoothed)
        smooth_motion = cv.getPerspectiveTransform(self.corners, self.smoothed)
        return self.scale @ smooth_motion @ self.unscale
