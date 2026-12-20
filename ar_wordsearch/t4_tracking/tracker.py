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
        self.previous = gray
        self.error = 0.
        self.smoothed = self.corners.copy()
        self.displacement = 0.

    def advance(self, gray):
        """Return the mapping from the solved frame, or None after losing lock."""
        if gray.shape != self.previous.shape or self.points is None or len(self.points) < 12:
            return None
        points, forward, _ = cv.calcOpticalFlowPyrLK(self.previous, gray, self.points, None)
        if points is None:
            return None
        back, backward, _ = cv.calcOpticalFlowPyrLK(gray, self.previous, points, None)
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
        if len(points) < 12 or inliers.mean() < .65:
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
        self.anchors, self.points, self.previous = anchors, points, gray
        self.displacement = float(np.linalg.norm(corners-self.smoothed, axis=1).max())
        # Damp subpixel jitter, follow larger intentional movement immediately.
        alpha = min(1., .32 + .3*self.displacement)
        self.smoothed += alpha*(corners-self.smoothed)
        smooth_motion = cv.getPerspectiveTransform(self.corners, self.smoothed)
        return self.scale @ smooth_motion @ self.unscale
