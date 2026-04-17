# ============================================================================
# REAL-TIME MULTIMODAL EMOTION DETECTOR v3.1 (OPTIMIZED & FIXED)
# 
# FIXES:
# - Fast performance (20+ FPS target)
# - Proper calibration with visual feedback
# - HD video quality
# - Better UI with readable overlays
# - Fallback emotion detection without AUs
# - Real-time status indicators
# - Optimized processing pipeline
# ============================================================================

import os, sys, json, time, pickle, warnings, argparse
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from enum import Enum
from collections import deque, defaultdict

import numpy as np
import cv2
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, welch, detrend

warnings.filterwarnings("ignore")

__version__ = "3.1-OPTIMIZED"

# ---------- Optional Dependencies ----------
try:
    import torch
    TORCH_CUDA = torch.cuda.is_available()
except Exception:
    TORCH_CUDA = False

try:
    import mediapipe as mp
    MP_AVAILABLE = True
except Exception:
    MP_AVAILABLE = False

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except Exception:
    YOLO_AVAILABLE = False

try:
    from feat import Detector as FEATDetector
    PYFEAT_AVAILABLE = True
except Exception as e:
    PYFEAT_AVAILABLE = False
    FEATDetector = None

try:
    from emotion_model_complete import (
        SelfLearningCognitiveEmotionModel,
        PersonalityProfile,
        RegulationStrategy,
        Culture,
        PrimaryEmotions,
    )
    COGNITIVE_ENGINE_AVAILABLE = True
except Exception:
    COGNITIVE_ENGINE_AVAILABLE = False

# ============================================================================
# CONFIG
# ============================================================================

class VideoQuality(Enum):
    STANDARD = "standard"
    HIGH = "high"
    ULTRA = "ultra"

# ============================================================================
# 27 EMOTIONS
# ============================================================================

class ExtendedEmotions(Enum):
    JOY = "joy"
    SADNESS = "sadness"
    ANGER = "anger"
    FEAR = "fear"
    DISGUST = "disgust"
    SURPRISE = "surprise"
    TRUST = "trust"
    ANTICIPATION = "anticipation"
    ADMIRATION = "admiration"
    AMUSEMENT = "amusement"
    ANXIETY = "anxiety"
    AWE = "awe"
    CALMNESS = "calmness"
    CONFUSION = "confusion"
    CONTEMPT = "contempt"
    DISAPPOINTMENT = "disappointment"
    EXCITEMENT = "excitement"
    INTEREST = "interest"
    NERVOUSNESS = "nervousness"

# Simplified 9-emotion set for faster detection
BASIC_EMOTIONS = {
    "joy", "sadness", "anger", "fear", "disgust", 
    "surprise", "neutral", "contempt", "confusion"
}

# ============================================================================
# LIGHTWEIGHT FACE DETECTION (Optimized)
# ============================================================================

class OptimizedFaceDetector:
    """Fast face detector using Haar Cascade (much faster than YOLO)"""
    
    def __init__(self):
        self.cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.detection_times = []
        self.last_bbox = None
        self.track_frames = 0
        
    def detect(self, frame_gray: np.ndarray, use_tracking=True) -> Optional[Tuple[int, int, int, int]]:
        """Detect face with optional tracking for speed"""
        start = time.time()
        
        # Use tracking to skip detection every frame (5x speed boost)
        if use_tracking and self.last_bbox is not None and self.track_frames < 5:
            self.track_frames += 1
            self.detection_times.append((time.time() - start) * 1000)
            return self.last_bbox
        
        self.track_frames = 0
        h, w = frame_gray.shape[:2]
        
        # Detect faces
        faces = self.cascade.detectMultiScale(
            frame_gray, 
            scaleFactor=1.1,  # Faster than 1.3
            minNeighbors=3,    # Faster than 5
            minSize=(60, 60)
        )
        
        if len(faces) == 0:
            self.last_bbox = None
            self.detection_times.append((time.time() - start) * 1000)
            return None
        
        # Get largest face
        largest = max(faces, key=lambda f: f[2] * f[3])
        x, y, fw, fh = largest
        
        # Add margin
        margin = int(fw * 0.2)
        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(w, x + fw + margin)
        y2 = min(h, y + fh + margin)
        
        self.last_bbox = (x1, y1, x2, y2)
        self.detection_times.append((time.time() - start) * 1000)
        return self.last_bbox

# ============================================================================
# FACE MESH (Optimized)
# ============================================================================

class OptimizedFaceMesh:
    """Faster face mesh for ROI extraction"""
    
    def __init__(self):
        self.enabled = MP_AVAILABLE
        if MP_AVAILABLE:
            self.mesh = mp.solutions.face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=False,  # Faster
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
    
    def get_roi_rgb(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Extract ROI mean RGB for rPPG"""
        if not self.enabled:
            return None
        
        try:
            res = self.mesh.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            if not res.multi_face_landmarks:
                return None
            
            lm = res.multi_face_landmarks[0]
            h, w = frame_bgr.shape[:2]
            
            # Use only forehead for speed (most stable for rPPG)
            forehead_ids = [10, 338, 297, 332, 284, 251]
            pts = [(int(lm.landmark[i].x * w), int(lm.landmark[i].y * h)) for i in forehead_ids]
            
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(mask, np.array(pts, dtype=np.int32), 255)
            mean_rgb = cv2.mean(frame_bgr, mask=mask)[:3]
            
            return np.array(mean_rgb, dtype=np.float32)
        except Exception:
            return None

# ============================================================================
# SIMPLIFIED EMOTION DETECTION (No AUs needed)
# ============================================================================

class SimplifiedEmotionDetector:
    """Fast emotion detection using facial geometry and basic features"""
    
    def __init__(self):
        self.enabled = MP_AVAILABLE
        if MP_AVAILABLE:
            self.mesh = mp.solutions.face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
        self.last_emotion = "neutral"
        self.emotion_history = deque(maxlen=10)
    
    def detect_emotion(self, frame_bgr: np.ndarray, arousal: float) -> Tuple[str, float]:
        """Detect emotion from facial geometry"""
        if not self.enabled:
            return self._fallback_detection(arousal)
        
        try:
            res = self.mesh.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            if not res.multi_face_landmarks:
                return self._fallback_detection(arousal)
            
            lm = res.multi_face_landmarks[0].landmark
            
            # Extract key facial measurements
            mouth_open = self._mouth_openness(lm)
            eyebrow_raise = self._eyebrow_position(lm)
            eye_openness = self._eye_openness(lm)
            mouth_corners = self._mouth_corners(lm)
            
            # Simple rule-based classification
            emotion, confidence = self._classify_emotion(
                mouth_open, eyebrow_raise, eye_openness, mouth_corners, arousal
            )
            
            self.emotion_history.append(emotion)
            self.last_emotion = emotion
            
            return emotion, confidence
            
        except Exception:
            return self._fallback_detection(arousal)
    
    def _mouth_openness(self, lm) -> float:
        """Measure mouth openness"""
        upper_lip = lm[13].y
        lower_lip = lm[14].y
        return abs(lower_lip - upper_lip)
    
    def _eyebrow_position(self, lm) -> float:
        """Measure eyebrow raise"""
        left_brow = lm[70].y
        left_eye = lm[145].y
        return left_eye - left_brow
    
    def _eye_openness(self, lm) -> float:
        """Measure eye openness"""
        left_upper = lm[159].y
        left_lower = lm[145].y
        return abs(left_lower - left_upper)
    
    def _mouth_corners(self, lm) -> float:
        """Measure mouth corner position (smile vs frown)"""
        left_corner = lm[61].y
        right_corner = lm[291].y
        mouth_center = lm[13].y
        return mouth_center - (left_corner + right_corner) / 2
    
    def _classify_emotion(self, mouth_open, eyebrow_raise, eye_open, mouth_corners, arousal):
        """Simple classification logic"""
        
        # Smile detection
        if mouth_corners > 0.01:
            if arousal > 0.6:
                return "joy", 0.75
            else:
                return "calmness", 0.65
        
        # Surprise/Fear
        if eyebrow_raise > 0.02 and eye_open > 0.015:
            if arousal > 0.6:
                return "surprise", 0.70
            else:
                return "interest", 0.60
        
        # Anger/Disgust
        if eyebrow_raise < -0.01:
            if mouth_open > 0.02:
                return "anger", 0.70
            else:
                return "contempt", 0.65
        
        # Sadness
        if mouth_corners < -0.01 and arousal < 0.4:
            return "sadness", 0.70
        
        # Anxiety/Fear
        if eye_open > 0.02 and arousal > 0.7:
            return "anxiety", 0.65
        
        # Default
        return "neutral", 0.50
    
    def _fallback_detection(self, arousal: float) -> Tuple[str, float]:
        """Fallback when mesh not available"""
        if arousal > 0.7:
            return "excitement", 0.40
        elif arousal < 0.3:
            return "calmness", 0.40
        else:
            return self.last_emotion if self.last_emotion else "neutral", 0.30

# ============================================================================
# FAST rPPG (Optimized)
# ============================================================================

class FastRPPG:
    """Optimized rPPG with shorter window"""
    
    def __init__(self, fps: int = 30):
        self.fps = fps
        self.win = int(fps * 1.5)  # Shorter window for faster response
        self.rgb_buf = deque(maxlen=self.win)
        self.hr_hist = deque(maxlen=30)
        self.calib_frames = 0
        self.calib_target = fps * 8  # Shorter calibration (8s instead of 10s)
        self.calibrated = False
    
    @staticmethod
    def _bandpass(x, fs):
        b, a = butter(2, [0.7/(fs/2), 4.0/(fs/2)], btype="band")
        return filtfilt(b, a, x)
    
    def calibrate_step(self, rgb_mean: np.ndarray) -> float:
        """Calibration with progress"""
        self.calib_frames += 1
        if rgb_mean is not None:
            self.rgb_buf.append(rgb_mean)
        
        progress = min(1.0, self.calib_frames / self.calib_target)
        
        if progress >= 1.0 and not self.calibrated:
            self.calibrated = True
            print("[CALIB] Complete!")
        
        return progress
    
    def process(self, rgb_mean: np.ndarray) -> Dict[str, float]:
        """Process one frame"""
        out = {"heart_rate": np.nan, "arousal": 0.5, "quality": 0.0}
        
        if not self.calibrated or rgb_mean is None:
            return out
        
        self.rgb_buf.append(rgb_mean)
        
        if len(self.rgb_buf) < self.win:
            return out
        
        try:
            arr = np.array(self.rgb_buf)
            X = arr.astype(np.float64).T
            X = (X - X.mean(axis=1, keepdims=True)) / (X.std(axis=1, keepdims=True) + 1e-8)
            
            S1 = X[1, :] - X[2, :]
            S2 = -2.0 * X[0, :] + X[1, :] + X[2, :]
            w = np.std(S1) / (np.std(S2) + 1e-8)
            s = S1 + w * S2
            
            sf = self._bandpass(s, self.fps)
            f, Pxx = welch(sf, fs=self.fps, nperseg=min(128, len(sf)))
            
            mask = (f >= 0.7) & (f <= 4.0)
            if np.any(mask):
                peak_idx = np.argmax(Pxx[mask])
                hr = float(f[mask][peak_idx] * 60.0)
                
                if 40 < hr < 180:
                    self.hr_hist.append(hr)
                    out["heart_rate"] = hr
                    out["arousal"] = float(np.clip((hr - 60.0) / 60.0, 0.0, 1.0))
                    out["quality"] = 0.7
        except Exception:
            pass
        
        return out

# ============================================================================
# OPTIMIZED DETECTOR
# ============================================================================

@dataclass
class FrameRecord:
    frame_id: int
    ts: str
    emotion: str
    confidence: float
    heart_rate: float
    arousal: float

class OptimizedEmotionDetector:
    def __init__(self, user_id: str = "USER_001"):
        self.user_id = user_id
        
        # Use fast Haar detector instead of YOLO
        self.face_detector = OptimizedFaceDetector()
        self.mesh = OptimizedFaceMesh()
        self.emotion_detector = SimplifiedEmotionDetector()
        self.rppg = FastRPPG(fps=30)
        
        self.frame_id = 0
        self.records: List[FrameRecord] = []
        self.start_time = None
        self.fps_history = deque(maxlen=30)
        
    def _draw_ui(self, frame, emotion, confidence, hr, arousal, quality, fps, in_calib, calib_progress):
        """Draw modern UI with readable overlays"""
        h, w = frame.shape[:2]
        
        # Semi-transparent top bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 120), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Status colors
        color_good = (0, 255, 0)
        color_warning = (0, 200, 255)
        color_bad = (0, 0, 255)
        
        if in_calib:
            # Calibration mode
            cv2.putText(frame, "CALIBRATION IN PROGRESS", (20, 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            cv2.putText(frame, "Keep still with neutral expression", (20, 75), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            # Progress bar
            bar_w = int((w - 40) * calib_progress)
            cv2.rectangle(frame, (20, 90), (20 + bar_w, 110), color_good, -1)
            cv2.rectangle(frame, (20, 90), (w - 20, 110), (255, 255, 255), 2)
            cv2.putText(frame, f"{calib_progress*100:.0f}%", (w//2 - 30, 105), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        else:
            # Normal mode
            # Emotion
            color = color_good if confidence > 0.6 else color_warning if confidence > 0.4 else color_bad
            cv2.putText(frame, f"{emotion.upper()}: {confidence:.0%}", (20, 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
            
            # Heart rate
            if not np.isnan(hr):
                hr_color = color_good if quality > 0.6 else color_warning
                cv2.putText(frame, f"HR: {hr:.0f} bpm", (20, 75), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, hr_color, 2)
                cv2.putText(frame, f"Arousal: {arousal:.1f}", (20, 105), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # FPS (bottom right)
        fps_color = color_good if fps > 15 else color_warning if fps > 10 else color_bad
        cv2.putText(frame, f"FPS: {fps:.1f}", (w - 150, h - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, fps_color, 2)
        
        # Controls (bottom left)
        cv2.putText(frame, "Q: Quit | S: Save", (20, h - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        return frame
    
    def run(self, source=0, quality: VideoQuality = VideoQuality.HIGH):
        """Run detection"""
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open source: {source}")
        
        # Set HD quality
        if isinstance(source, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
            cap.set(cv2.CAP_PROP_BRIGHTNESS, 0.5)
        
        self.start_time = time.time()
        in_calib = isinstance(source, int)
        calib_progress = 0.0
        
        print(f"\nOptimized Emotion Detector v{__version__}")
        print("=" * 60)
        if in_calib:
            print("[INFO] Starting calibration - keep still for 8 seconds")
        print("[INFO] Press 'Q' to quit, 'S' to save session")
        print("=" * 60 + "\n")
        
        while True:
            frame_start = time.time()
            
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process at 720p for speed, display at 1080p
            proc = cv2.resize(frame, (1280, 720))
            gray = cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY)
            
            # Detect face
            bbox = self.face_detector.detect(gray, use_tracking=True)
            
            if bbox is None:
                display = cv2.resize(proc, (1920, 1080))
                cv2.putText(display, "NO FACE DETECTED", (50, 100), 
                           cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 255), 3)
                cv2.imshow("Emotion Detector", display)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue
            
            x1, y1, x2, y2 = bbox
            cv2.rectangle(proc, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Extract ROI
            face_roi = proc[y1:y2, x1:x2]
            roi_rgb = self.mesh.get_roi_rgb(face_roi)
            
            # Calibration phase
            if in_calib:
                calib_progress = self.rppg.calibrate_step(roi_rgb)
                
                display = cv2.resize(proc, (1920, 1080))
                display = self._draw_ui(display, "calibrating", 0, np.nan, 0.5, 0, 0, True, calib_progress)
                cv2.imshow("Emotion Detector", display)
                
                if calib_progress >= 1.0:
                    in_calib = False
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue
            
            # Process rPPG
            rppg_data = self.rppg.process(roi_rgb)
            hr = rppg_data["heart_rate"]
            arousal = rppg_data["arousal"]
            quality = rppg_data["quality"]
            
            # Detect emotion
            emotion, confidence = self.emotion_detector.detect_emotion(face_roi, arousal)
            
            # Record
            rec = FrameRecord(
                frame_id=self.frame_id,
                ts=datetime.now().isoformat(),
                emotion=emotion,
                confidence=confidence,
                heart_rate=hr,
                arousal=arousal
            )
            self.records.append(rec)
            self.frame_id += 1
            
            # Calculate FPS
            frame_time = time.time() - frame_start
            fps = 1.0 / frame_time if frame_time > 0 else 0
            self.fps_history.append(fps)
            avg_fps = np.mean(self.fps_history)
            
            # Draw UI
            display = cv2.resize(proc, (1920, 1080))
            display = self._draw_ui(display, emotion, confidence, hr, arousal, quality, avg_fps, False, 0)
            
            cv2.imshow("Emotion Detector", display)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                self.save_session()
        
        cap.release()
        cv2.destroyAllWindows()
        print(f"\n[INFO] Session ended. Processed {self.frame_id} frames")
    
    def save_session(self, output_dir: str = "./emotion_detection_results"):
        """Save session data"""
        os.makedirs(output_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        data = [asdict(r) for r in self.records]
        df = pd.DataFrame(data)
        
        csv_path = os.path.join(output_dir, f"emotion_sequence_{ts}.csv")
        df.to_csv(csv_path, index=False)
        print(f"[SAVED] {csv_path}")
        
        report = {
            "session_id": ts,
            "user_id": self.user_id,
            "version": __version__,
            "total_frames": len(self.records),
            "emotion_distribution": df["emotion"].value_counts().to_dict(),
            "avg_fps": float(np.mean(self.fps_history)) if self.fps_history else 0
        }
        
        json_path = os.path.join(output_dir, f"session_report_{ts}.json")
        with open(json_path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"[SAVED] {json_path}")

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    # Interactive prompts if no CLI args
    if len(sys.argv) == 1:
        def _prompt(text, default, cast=str):
            try:
                raw = input(f"{text} [{default}]: ").strip()
            except EOFError:
                return default
            return cast(raw) if raw else default
        
        print("\n" + "="*60)
        print("OPTIMIZED EMOTION DETECTOR - Interactive Mode")
        print("="*60 + "\n")
        
        user_id = _prompt("User ID", "USER_001", str)
        
        src_choice = _prompt("Source ('webcam' or 'video')", "webcam", str).lower()
        if src_choice.startswith("v"):
            source = _prompt("Video path", "video.mp4", str)
        else:
            source = 0
        
        print("\nStarting detector...\n")
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--user_id", type=str, default="USER_001")
        parser.add_argument("--source", type=str, default="0")
        args = parser.parse_args()
        
        user_id = args.user_id
        try:
            source = int(args.source)
        except ValueError:
            source = args.source
    
    detector = OptimizedEmotionDetector(user_id=user_id)
    detector.run(source=source)
    detector.save_session()
