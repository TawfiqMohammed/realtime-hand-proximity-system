"""
Hand Tracking Danger Detection System:
- API Cleanup: Separated distance calculation from state update logic in VirtualBoundary.
- Type Safety: Fixed return type mismatches and added strict typing.
- UX Polish: HUD now persists last known state when tracking is momentarily lost.
- Code Hygiene: Removed dead code (unused returns in UI helpers) and consolidated ROI logic.
- Docstrings: Updated to accurately reflect Hysteresis behavior.
"""

import cv2
import numpy as np
import math
import time
import sys
from enum import Enum, auto
from dataclasses import dataclass
from typing import Tuple, Optional, List, Any

# -----------------------------------------------------------------------------
# Configuration & Constants
# -----------------------------------------------------------------------------

@dataclass
class SystemConfig:
    # Camera Settings
    camera_id: int = 0
    mirror_camera: bool = True
    
    # Performance Optimization
    # We process CV on a smaller frame for speed, then scale visuals up
    processing_width: int = 320 
    
    # Hand Detection (Relative sizes are Resolution Independent)
    min_hand_area_ratio: float = 0.015  # Hand must be at least 1.5% of screen
    max_hand_area_ratio: float = 0.40   # Hand cannot be more than 40% (avoids walls)
    smoothing_factor: float = 0.4       # 0.1 (smooth) to 1.0 (twitchy)
    
    # Face Masking
    face_padding_ratio: float = 0.15    # Padding relative to face size
    
    # Virtual Boundary (Pixels, relative to display size)
    # Using Hysteresis: We need to get closer to trigger danger than to leave it
    boundary_box_size: int = 200
    danger_enter_thresh: int = 50
    danger_exit_thresh: int = 70
    warning_enter_thresh: int = 150
    warning_exit_thresh: int = 170

# -----------------------------------------------------------------------------
# State Management
# -----------------------------------------------------------------------------

class SafetyState(Enum):
    SAFE = auto()
    WARNING = auto()
    DANGER = auto()

@dataclass
class HandPosition:
    centroid: Tuple[int, int]
    fingertip: Optional[Tuple[int, int]]
    contour: np.ndarray
    confidence: float

# -----------------------------------------------------------------------------
# Computer Vision Pipeline
# -----------------------------------------------------------------------------

class HandDetector:
    def __init__(self, config: SystemConfig):
        self.cfg = config
        self.hand_hist: Optional[np.ndarray] = None
        self.background: Optional[np.ndarray] = None
        self.prev_center: Optional[Tuple[int, int]] = None
        
        # Load resources
        self.face_cascade = self._load_face_cascade()
        
    def _load_face_cascade(self) -> Optional[cv2.CascadeClassifier]:
        try:
            path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            cascade = cv2.CascadeClassifier(path)
            if cascade.empty():
                print("WARNING: Failed to load Haar Cascade XML. Face masking disabled.")
                return None
            return cascade
        except Exception as e:
            print(f"WARNING: Face detector error: {e}")
            return None

    def reset_calibration(self) -> None:
        """Fully resets tracking state."""
        self.hand_hist = None
        self.prev_center = None
        # Note: We do NOT reset background by default as it might still be valid.
        # Background reset is handled explicitly by the user if needed.

    def capture_background(self, frame: np.ndarray) -> None:
        """Captures static background for subtraction."""
        # Blur heavily to ignore sensor noise
        self.background = cv2.GaussianBlur(frame, (21, 21), 0)
        print("Background captured.")

    def calibrate_skin(self, frame: np.ndarray, roi_rect: Tuple[int, int, int, int]) -> None:
        """Calculates histogram from ROI."""
        x, y, w, h = roi_rect
        # Ensure ROI is within bounds
        h_frame, w_frame = frame.shape[:2]
        x, y = max(0, x), max(0, y)
        w, h = min(w, w_frame - x), min(h, h_frame - y)
        
        roi = frame[y:y+h, x:x+w]
        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # Calculate Hue-Saturation histogram (ignore Value/Brightness)
        self.hand_hist = cv2.calcHist([hsv_roi], [0, 1], None, [180, 256], [0, 180, 0, 256])
        cv2.normalize(self.hand_hist, self.hand_hist, 0, 255, cv2.NORM_MINMAX)
        print("Skin calibration successful.")

    def detect(self, frame: np.ndarray) -> Optional[HandPosition]:
        """
        Main detection pipeline.
        Args:
            frame: Downscaled processing frame
        """
        if self.hand_hist is None:
            return None

        # 1. Histogram Backprojection
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        prob_map = cv2.calcBackProject([hsv], [0, 1], self.hand_hist, [0, 180, 0, 256], 1)
        
        # 2. Noise Removal (Morphology)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        prob_map = cv2.filter2D(prob_map, -1, kernel)
        _, skin_mask = cv2.threshold(prob_map, 60, 255, cv2.THRESH_BINARY)
        
        # 3. Background Subtraction (If available)
        if self.background is not None:
            # Resize background to match current processing frame size if needed
            if self.background.shape != frame.shape:
                bg_resized = cv2.resize(self.background, (frame.shape[1], frame.shape[0]))
            else:
                bg_resized = self.background

            blurred_frame = cv2.GaussianBlur(frame, (21, 21), 0)
            diff = cv2.absdiff(bg_resized, blurred_frame)
            diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
            _, fg_mask = cv2.threshold(diff_gray, 25, 255, cv2.THRESH_BINARY)
            
            # Combine: Must be Skin Color AND Foreground
            skin_mask = cv2.bitwise_and(skin_mask, skin_mask, mask=fg_mask)

        # 4. Cleanup Mask
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        # 5. Face Masking
        if self.face_cascade:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 3)
            for (fx, fy, fw, fh) in faces:
                pad = int(fw * self.cfg.face_padding_ratio)
                cv2.rectangle(skin_mask, (fx - pad, fy - pad), 
                              (fx + fw + pad, fy + fh + pad*3), (0, 0, 0), -1)

        # 6. Contour Extraction
        contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            self.prev_center = None
            return None

        # 7. Contour Filtering (Resolution Independent)
        frame_area = frame.shape[0] * frame.shape[1]
        min_area = self.cfg.min_hand_area_ratio * frame_area
        max_area = self.cfg.max_hand_area_ratio * frame_area
        
        valid_contours = [c for c in contours if min_area < cv2.contourArea(c) < max_area]
        
        if not valid_contours:
            self.prev_center = None
            return None

        # 8. Selection Logic (Proximity or Max Area)
        best_contour = self._select_best_contour(valid_contours)
        
        # 9. Calculate Centroid
        M = cv2.moments(best_contour)
        if M["m00"] == 0: return None
        
        raw_cx = int(M["m10"] / M["m00"])
        raw_cy = int(M["m01"] / M["m00"])
        
        # 10. Temporal Smoothing (EMA)
        smooth_cx, smooth_cy = self._apply_smoothing(raw_cx, raw_cy)
        
        # 11. Fingertip Detection
        fingertip = self._detect_fingertip(best_contour, (smooth_cx, smooth_cy))
        
        # 12. Confidence Score
        confidence = min(cv2.contourArea(best_contour) / (frame_area * 0.1), 1.0)
        
        return HandPosition((smooth_cx, smooth_cy), fingertip, best_contour, confidence)

    def _select_best_contour(self, candidates: List[np.ndarray]) -> np.ndarray:
        # If we have a history, prioritize contours close to previous position
        if self.prev_center is not None:
            prev_x, prev_y = self.prev_center
            # Lambda: Sort by distance to previous center
            candidates.sort(key=lambda c: self._dist_sq_to_center(c, prev_x, prev_y))
            # Check if closest is reasonably close (e.g., within 20% of screen width)
            # Simplification: just take the closest one that is valid
            return candidates[0] 
        
        # Otherwise, assume hand is the largest valid object
        return max(candidates, key=cv2.contourArea)

    def _dist_sq_to_center(self, contour: np.ndarray, x: int, y: int) -> float:
        M = cv2.moments(contour)
        if M["m00"] == 0: return float('inf')
        cx, cy = int(M["m10"]/M["m00"]), int(M["m01"]/M["m00"])
        return (cx - x)**2 + (cy - y)**2

    def _apply_smoothing(self, x: int, y: int) -> Tuple[int, int]:
        if self.prev_center is None:
            self.prev_center = (x, y)
            return x, y
        
        alpha = self.cfg.smoothing_factor
        prev_x, prev_y = self.prev_center
        new_x = int(alpha * x + (1 - alpha) * prev_x)
        new_y = int(alpha * y + (1 - alpha) * prev_y)
        self.prev_center = (new_x, new_y)
        return new_x, new_y

    def _detect_fingertip(self, contour: np.ndarray, centroid: Tuple[int, int]) -> Optional[Tuple[int, int]]:
        cx, cy = centroid
        hull = cv2.convexHull(contour, returnPoints=True)
        if len(hull) == 0:
            return None

        max_d2 = 0
        farthest = None
        for pt in hull:
            px, py = pt[0]
            # Only consider points above or near the centroid (to avoid wrist)
            if py > cy + 10:
                continue
            d2 = (px - cx)**2 + (py - cy)**2
            if d2 > max_d2:
                max_d2 = d2
                farthest = (px, py)

        return farthest


# -----------------------------------------------------------------------------
# Virtual World Logic
# -----------------------------------------------------------------------------

class VirtualBoundary:
    def __init__(self, config: SystemConfig, center_pos: Tuple[int, int]):
        self.cfg = config
        self.cx, self.cy = center_pos
        self.current_state = SafetyState.SAFE
        
        # Pre-calculate half-size for drawing
        self.half_size = self.cfg.boundary_box_size // 2

    def distance_to(self, point: Tuple[int, int]) -> float:
        """Calculates Euclidean distance from point to the box edge."""
        px, py = point
        # Box bounds
        left = self.cx - self.half_size
        right = self.cx + self.half_size
        top = self.cy - self.half_size
        bottom = self.cy + self.half_size
        
        # Closest point on box (AABB clamp)
        cl_x = max(left, min(px, right))
        cl_y = max(top, min(py, bottom))
        
        return math.sqrt((px - cl_x)**2 + (py - cl_y)**2)

    def update_state(self, dist: float) -> SafetyState:
        """
        Updates internal state based on distance using Hysteresis logic.
        Returns the new state.
        """
        if self.current_state == SafetyState.SAFE:
            if dist < self.cfg.warning_enter_thresh:
                self.current_state = SafetyState.WARNING

        elif self.current_state == SafetyState.WARNING:
            if dist < self.cfg.danger_enter_thresh:
                self.current_state = SafetyState.DANGER
            elif dist > self.cfg.warning_exit_thresh:
                self.current_state = SafetyState.SAFE

        elif self.current_state == SafetyState.DANGER:
            if dist > self.cfg.danger_exit_thresh:
                self.current_state = SafetyState.WARNING
                
        return self.current_state

    def draw(self, frame: np.ndarray):
        color = {
            SafetyState.SAFE: (0, 255, 0),
            SafetyState.WARNING: (0, 255, 255),
            SafetyState.DANGER: (0, 0, 255)
        }[self.current_state]
        
        top_left = (self.cx - self.half_size, self.cy - self.half_size)
        btm_right = (self.cx + self.half_size, self.cy + self.half_size)
        
        cv2.rectangle(frame, top_left, btm_right, color, 3)
        cv2.putText(frame, "TARGET", (top_left[0]+5, top_left[1]+25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

# -----------------------------------------------------------------------------
# Main Application
# -----------------------------------------------------------------------------

class DangerDetectionApp:
    def __init__(self):
        self.cfg = SystemConfig()
        self.cap = cv2.VideoCapture(self.cfg.camera_id)
        
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {self.cfg.camera_id}")
            
        self.detector = HandDetector(self.cfg)
        
        # Boundary will be initialized once we know frame size
        self.boundary: Optional[VirtualBoundary] = None
        
        # App State
        self.is_calibrated_bg = False
        self.is_calibrated_skin = False
        
        # FPS Tracking
        self.prev_frame_time = 0.0
        self.fps = 0.0

    def run(self):
        print("Initializing System... Press 'q' to quit.")
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("Error: Frame capture failed.")
                    break
                
                if self.cfg.mirror_camera:
                    frame = cv2.flip(frame, 1)

                # Initialize boundary once based on real resolution
                if self.boundary is None:
                    h, w = frame.shape[:2]
                    self.boundary = VirtualBoundary(self.cfg, (w//2, h//2 - 50))
                
                # --- Pipeline Start ---
                
                # 1. Scaling: Process on small image, Draw on big image
                # Calculate scale factor
                scale = self.cfg.processing_width / frame.shape[1]
                small_frame = cv2.resize(frame, None, fx=scale, fy=scale)
                
                # 2. Logic based on state
                if not self.is_calibrated_skin:
                    self._draw_calibration_ui(frame)
                else:
                    self._run_tracking_loop(frame, small_frame, scale)

                # 3. FPS Calculation (Exponential Moving Average)
                curr_time = time.time()
                inst_fps = 1.0 / (curr_time - self.prev_frame_time + 1e-5)
                self.fps = 0.9 * self.fps + 0.1 * inst_fps
                self.prev_frame_time = curr_time
                
                cv2.putText(frame, f"FPS: {int(self.fps)}", (frame.shape[1]-120, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                cv2.imshow("Hand Tracking System", frame)
                
                # Input Handling
                if self._handle_input(frame):
                    break
                    
        finally:
            self.cap.release()
            cv2.destroyAllWindows()

    def _run_tracking_loop(self, display_frame, proc_frame, scale):
        # DETECT (on small frame)
        hand_data = self.detector.detect(proc_frame)
        
        # Default to persisting previous state if lost
        # This prevents flickering HUD when hand is momentarily obscured
        current_state = self.boundary.current_state
        dist = 0.0 
        
        if hand_data:
            # Scale coordinates back to display size
            inv_scale = 1.0 / scale
            
            # Helper to scale point
            def to_disp(pt): return (int(pt[0] * inv_scale), int(pt[1] * inv_scale))
            
            disp_centroid = to_disp(hand_data.centroid)
            # Use fingertip if found, else centroid
            track_pt_proc = hand_data.fingertip if hand_data.fingertip else hand_data.centroid
            disp_track_pt = to_disp(track_pt_proc)
            
            # LOGIC (using display coordinates for boundary)
            # 1. Calculate Distance
            dist = self.boundary.distance_to(disp_track_pt)
            # 2. Update State
            current_state = self.boundary.update_state(dist)
            
            # VISUALS
            # Draw contours need scaling too - complex, so we just draw hull/points
            # Or re-scale contour array
            scaled_cnt = (hand_data.contour * inv_scale).astype(np.int32)
            cv2.drawContours(display_frame, [scaled_cnt], -1, (0, 255, 0), 2)
            
            cv2.line(display_frame, disp_track_pt, (self.boundary.cx, self.boundary.cy), (200, 200, 200), 1)
            cv2.circle(display_frame, disp_centroid, 5, (255, 0, 255), -1)
            cv2.circle(display_frame, disp_track_pt, 8, (0, 255, 255), -1)

        # Draw World
        self.boundary.draw(display_frame)
        self._draw_hud(display_frame, current_state, dist)

    def _draw_hud(self, frame, state, dist):
        color = {
            SafetyState.SAFE: (0, 255, 0),
            SafetyState.WARNING: (0, 255, 255),
            SafetyState.DANGER: (0, 0, 255)
        }[state]
        
        cv2.putText(frame, f"STATUS: {state.name}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(frame, f"DIST: {int(dist)}", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        
        if state == SafetyState.DANGER:
            h, w = frame.shape[:2]
            msg = "DANGER DANGER"
            font_scale = 2.0
            size = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 4)[0]
            cv2.putText(frame, msg, ((w - size[0])//2, h - 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 255), 4)

    def _get_calibration_box(self, frame_shape: Tuple[int, ...]) -> Tuple[int, int, int]:
        h, w = frame_shape[:2]
        box_s = 200
        x, y = (w - box_s)//2, (h - box_s)//2
        return x, y, box_s

    def _draw_calibration_ui(self, frame):
        # Draw overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), frame.shape[:2][::-1], (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Instructions
        cv2.putText(frame, "SETUP MODE", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        c_bg = (0, 255, 0) if self.is_calibrated_bg else (0, 0, 255)
        txt_bg = "[DONE]" if self.is_calibrated_bg else "[TODO]"
        cv2.putText(frame, f"1. Empty View -> Press 'b' {txt_bg}", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, c_bg, 2)
        
        cv2.putText(frame, "2. Hand in Box -> Press 'c'", (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        
        # Draw Calibration Box using helper
        x, y, box_s = self._get_calibration_box(frame.shape)
        cv2.rectangle(frame, (x, y), (x+box_s, y+box_s), (0, 255, 0), 2)

    def _handle_input(self, frame) -> bool:
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            return True
        
        elif key == ord('b'):
            # Must capture background on the SMALL processing frame to match pipeline
            scale = self.cfg.processing_width / frame.shape[1]
            small_frame = cv2.resize(frame, None, fx=scale, fy=scale)
            self.detector.capture_background(small_frame)
            self.is_calibrated_bg = True
            
        elif key == ord('c'):
            if not self.is_calibrated_bg:
                print("!! Capture Background ('b') First !!")
                return False
                
            # Calibrate skin on SMALL frame
            scale = self.cfg.processing_width / frame.shape[1]
            small_frame = cv2.resize(frame, None, fx=scale, fy=scale)
            
            # Calculate ROI on small frame using helper
            big_x, big_y, big_box_s = self._get_calibration_box(frame.shape)
            
            # Scale ROI down
            s_x = int(big_x * scale)
            s_y = int(big_y * scale)
            s_w = int(big_box_s * scale)
            
            self.detector.calibrate_skin(small_frame, (s_x, s_y, s_w, s_w))
            self.is_calibrated_skin = True
            
        elif key == ord('r'):
            print("Resetting System...")
            self.is_calibrated_bg = False
            self.is_calibrated_skin = False
            self.detector.reset_calibration()
            self.detector.background = None # Explicitly clear background on hard reset
            
        return False

if __name__ == "__main__":
    app = DangerDetectionApp()
    app.run()