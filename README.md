# Hand Tracking Danger Detection System

**Computer Vision Prototype**

A real-time hand tracking system built without pose-detection APIs like MediaPipe or OpenPose, using only classical computer vision techniques. The system detects a user's hand in the camera feed, tracks its fingertip, and warns when it approaches a virtual danger boundary on the screen.

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Technical Architecture](#-technical-architecture)
- [Installation](#-installation)
- [Usage](#-usage)
- [Performance Benchmarks](#-performance-benchmarks)
- [Algorithm Details](#-algorithm-details)
- [Project Structure](#-project-structure)
- [Future Enhancements](#-future-enhancements)
- [Known Limitations](#-known-limitations)
- [Academic Integrity Note](#-academic-integrity-note)

## 🎯 Overview

This prototype fulfills the Arvyax assignment requirements by implementing:

- **Real-time hand tracking using classical CV only**
  - No MediaPipe · No OpenPose · No cloud AI
- A virtual boundary that classifies proximity into:
  - **SAFE → WARNING → DANGER**
- Clear on-screen warnings including **"DANGER DANGER"**
- CPU-only performance ≥ 8 FPS (typically 20–30 FPS)
- Fully functioning real-time UI overlay

## ✨ Features

### 🖐️ Hand Detection

- **HSV Histogram Backprojection**
  - User-specific skin calibration from an ROI
  - More adaptive than fixed skin thresholds
- **Background Subtraction (optional)**
  - Removes static skin-colored objects (furniture, walls)
- **Morphology-based cleanup**
  - Contour extraction & filtering
  - Resolution-independent area ratios prevent false positives
- **Face Masking**
  - Haar cascade removes face region from hand detection

### 👉 Fingertip Tracking

- Convex hull of contour
- Farthest hull point above the centroid (to avoid wrist)
- Fallback to centroid if no valid fingertip found

### 📏 Proximity Logic

- Distance from fingertip to virtual boundary
- Hysteresis-based classification
- Prevents flickering between states

### 🚨 Visual Feedback

- **Color-coded virtual boundary:**
  - 🟢 SAFE
  - 🟡 WARNING
  - 🔴 DANGER
- FPS counter
- Distance readout
- Centerline to boundary
- **"DANGER DANGER"** flashing warning in danger zone

## 🏗️ Technical Architecture

```
DangerDetectionApp
├── HandDetector
│   ├── HSV histogram calibration
│   ├── Backprojection skin detection
│   ├── Background subtraction
│   ├── Morphology & contour extraction
│   └── Fingertip tracking via convex hull
│
├── VirtualBoundary
│   ├── Rectangle edge distance
│   ├── Hysteresis-based state transitions
│   └── Boundary visualization
│
└── Main Loop
    ├── Frame capture
    ├── Downscaled CV processing
    ├── Coordinate rescaling
    ├── State update
    └── UI rendering
```

### Technology Stack

- Python 3.8+
- OpenCV 4.x
- NumPy

## 📦 Installation

### Prerequisites

```bash
python --version
pip --version
```

### Install Dependencies

```bash
pip install opencv-python numpy
```

### Run the Application

```bash
python hand_tracking_system.py
```

## 🚀 Usage

### Controls

- `q` → Quit
- `b` → Capture background
- `c` → Calibrate skin histogram
- `r` → Reset all calibration

### Steps

1. Press `b` when the background is empty
2. Put your hand inside the calibration box → press `c`
3. Move your hand toward the green target box
4. Watch the state change:
   - **SAFE**
   - **WARNING**
   - **DANGER** (with "DANGER DANGER" banner)

### Tips

- Use even lighting
- Avoid sleeves covering the wrist
- Keep hand fully visible
- Avoid strong backlight or motion blur

## ⚡ Performance Benchmarks

On an Intel i5 laptop with 720p webcam:

| Metric | Observed |
|--------|----------|
| FPS (CPU-only) | 20–30 FPS |
| Latency | ~50 ms |
| Tracking stability | Good with normal lighting |
| Boundary transitions | Smooth due to hysteresis |

*These values naturally vary by hardware and lighting conditions.*

## 🔬 Algorithm Details

### 1. Skin Detection — HSV Histogram Backprojection

**Why this approach?**

- Adaptable to different skin tones
- More robust than fixed HSV/YCrCb thresholds
- Fast enough for real-time CPU performance

**Pipeline:**

1. User places hand in calibration ROI
2. Compute (H, S) histogram → normalize
3. For each frame: `calcBackProject()`
4. Threshold → morphology → mask
5. Combine with background subtraction (if background was captured)

### 2. Background Subtraction

- Capture heavily blurred reference frame
- On each frame:
  - Gaussian blur
  - Absolute difference
  - Threshold to detect motion
- Combined with skin mask to remove static skin-tone objects

### 3. Fingertip Detection

**Algorithm used:**

1. Extract convex hull
2. Compute distance from centroid to each hull point
3. Keep only points above the centroid (to avoid wrist)
4. Select farthest → fingertip
5. Fallback: use centroid

*Works well for upright hand poses.*

### 4. Distance-to-Boundary

Standard AABB (axis-aligned bounding box) clamp:

```python
closest_x = clamp(px, left, right)
closest_y = clamp(py, top, bottom)
distance = sqrt((px - closest_x)^2 + (py - closest_y)^2)
```

### 5. State Classification (Hysteresis)

| State | Enter < | Exit > |
|-------|---------|--------|
| WARNING | 150 px | 170 px |
| DANGER | 50 px | 70 px |

*This prevents flicker when hovering near a boundary.*

## 📁 Project Structure

```
hand_tracking_system/
│
├── hand_tracking_system.py     # Main application (DangerDetectionApp)
└── README.md
```

## 🚀 Future Enhancements

### Near-term

- Multi-hand tracking
- User-defined boundary placement
- Per-user calibration profiles

### Long-term

- Lightweight CNN for segmentation
- Gesture recognition
- 3D depth-based distance estimation
- Mobile/embedded deployment

## ⚠️ Known Limitations

- Works best with consistent lighting
- Long sleeves or wrist occlusions may confuse centroid
- Faces must be masked (Haar cascade is imperfect)
- Fingertip heuristic works best when hand is upright

## Academic Integrity Note

This system uses **only classical computer vision techniques**, including:

- HSV histogram backprojection
- Background subtraction
- Morphological operations
- Contours & convex hulls
- Geometric distance calculations
- Hysteresis-based state logic

**Not used:**

- ❌ MediaPipe
- ❌ OpenPose
- ❌ Deep learning / CNNs
- ❌ Cloud APIs
