# Namma Space — Room Video Capture Standard Operating Procedure (SOP)

This document explains why the initial sample video (`clip1`) produced spiky needle artifacts and provides the exact, proven procedure to capture any room cleanly for photorealistic 3D Gaussian Splatting and digital twin navigation.

---

## 🔍 Post-Mortem: Why `clip1` Looked Spiky & Distorted

1. **Straight Forward Walk (Zero Parallax)**:
   - In `clip1`, the camera walked in a straight line down the center looking directly forward.
   - **Why this breaks 3DGS**: Structure-from-Motion and 3D Gaussian Splatting need **triangulation parallax** (looking at each wall, corner, and desk from multiple distinct angles). When moving straight toward a surface, rays are almost collinear — 3DGS overfits by stretching Gaussians into **long, spiky needles along the camera view rays**.
2. **Moving People & Spinning Ceiling Fans**:
   - 7 people were walking, typing, and moving, and 3 ceiling fans were spinning.
   - **Why this breaks 3DGS**: NeRF and 3DGS assume a 100% static scene. Any moving object gets reconstructed as semi-transparent "ghost" floaters in mid-air.
3. **Repetitive Corrugated Metal Walls**:
   - Corrugated metal sheets have identical repeating vertical grooves with zero unique visual features.
   - Monocular feature matchers drift because groove #1 looks identical to groove #10.
4. **No Loop Closure**:
   - The walk started at the door and stopped at the back wall without returning to the entrance, accumulating drift.

---

## 🏆 The 5 Golden Rules for Room Video Recording

### 1. The "Two-Loop Orbit" Walking Pattern (Not Straight Line!)
* **Loop 1 (Facing Inward/Diagonal)**: Walk slowly around the outer perimeter of the room (~1 to 1.5 m from the walls), holding the phone at chest height, pointing diagonally across the room toward the center and opposite walls.
* **Loop 2 (Facing Outward & Lower)**: Walk a second loop at waist height, tilting slightly upward to capture wall-ceiling junctions and ceiling fixtures, then tilting slightly down to capture the floor and baseboards.
* **Return to Start (Loop Closure)**: Always finish the video recording at the exact same physical spot where you started (e.g., right inside the doorway) and hold still for 2 seconds. This enables Structure-from-Motion to close the mathematical loop and eliminate drift.

### 2. Camera Settings
* **Resolution & Frame Rate**: 1080p (or 4K) at 30 fps or 60 fps.
* **AE/AF Lock (CRITICAL)**: Tap and hold on the screen to **lock Auto-Exposure and Auto-Focus**. If exposure or focus changes from dark corners to bright lights, the neural optimizer gets confused by varying brightness.
* **Pacing**: Move like you are carrying a full cup of hot coffee — smooth, steady, no sudden jerky pans or rapid rotations. For a 10×6 m room, aim for **90 to 120 seconds**.

### 3. Room Preparation
* **Clear Moving People**: Ensure people step outside the room or remain completely still during the 90-second recording.
* **Turn Off Ceiling Fans**: Spinning fan blades turn into chaotic white blobs in 3D.
* **Add Texture to Featureless Walls**: If walls are blank white drywall or uniform metal sheets, temporarily tape 3–5 sticky notes, posters, or patterned papers at different heights. This gives visual feature trackers permanent anchor points.
* **Open Doors & Keep Windows Covered**: Keep interior doors open so doorways are visible; lower blinds or draw curtains if direct sunlight creates blinding lens flares.

### 4. Preferred Mobile Apps
| Tool | Platform | Best For | Output |
| :--- | :--- | :--- | :--- |
| **Stock Camera App (Video Mode)** | Any Android / iPhone | Quickest, zero install. Use 1080p 30fps + AE/AF lock. | `.mp4` / `.mov` |
| **PoseCam (ARCore RAW)** | Android | Captures metric 6-DoF trajectory + hardware ToF depth. | `session.zip` (supported directly in Stage 1) |
| **Scaniverse / Polycam** | iPhone (Pro with LiDAR) | Real-time on-device 3DGS export. | `.ply` / `.splat` (drag & drop directly into Namma Space) |
| **Record3D / Stray Scanner** | iPhone / iPad | RAW RGB-D + ARKit camera poses. | Folder with poses + depth |
