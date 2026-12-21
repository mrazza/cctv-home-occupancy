# House Presence Monitoring System (cctv-home-occupancy)

A private, high-performance local Linux pipeline to monitor presence in your home using realtime video streams (e.g. Nest cameras). It operates in a **"Fast & Slow"** fashion to optimize CPU utilization:
1. **Fast Stage (0% CPU idle)**: Continuous, ultra-lightweight pixel differencing with OpenCV.
2. **Slow Stage (Active AI)**: Activates YOLOv8 and ByteTrack to track people crossing virtual tripwires only when motion is detected.

Exposes a FastAPI endpoint that can be directly queried or hooked into a Mattermost Chatbot Slash Command.

---

## 🛠 Features
- **RTSP Input**: Integrated with local WebRTC-to-RTSP bridges (e.g. Scrypted or go2rtc).
- **CPU Optimized**: Uses background subtraction to wake/sleep the deep learning tracking logic.
- **Directional Crossing Math**: Uses geometric intersection and vector cross-product to detect entering vs. leaving.
- **Self-Correcting State Engine**: Maintains transactional SQLite DB representing household occupancy.
- **Queryable API**: FastAPI allows Mattermost bots to query "Is anyone home?" or fetch snapshots of recent entry/exit events.
- **Facial Crop Support**: Automatically isolates crops of faces/bodies for future facial identification.
- **Configurable Event Webhooks**: Instantly dispatches POST requests to an array of URLs when a tripwire crossing event is detected.

---

## 📐 Configuring Your Tripwire (Line-Crossing)

Every camera has a unique angle, so you must define the doorway boundary in `src/config.py` using normalized coordinates from `0.0` (top/left) to `1.0` (bottom/right).

### The "Left-Hand Rule" for Directed Vectors
The tripwire is represented as a directed vector starting at Point A $(x_1, y_1)$ and ending at Point B $(x_2, y_2)$. 

To determine which side of the line is **Inside** (incrementing occupancy) vs. **Outside** (decrementing occupancy), use the **Left-Hand Rule**:
> **Imagine standing at Point A and looking down the line towards Point B:**
> * Any crossing onto your **Left-hand side** is classified as **Inside (+1 / ENTER)**.
> * Any crossing onto your **Right-hand side** is classified as **Outside (-1 / LEAVE)**.

---

### Concrete Visual Examples (Screen Space)
In screen coordinates, the top-left corner is `(0.0, 0.0)` and the bottom-right corner is `(1.0, 1.0)`. Here is how the line direction maps visually:

#### 1. Horizontal Doorways
* **Drawing from Left to Right:** Point A is Left, Point B is Right.
  * Stand at A, look at B: Your Left hand points **downward**.
  * 🟢 **Inside (+1 / ENTER)** is visually **below** the line (higher Y values, closer to the bottom of the screen).
  * 🔴 **Outside (-1 / LEAVE)** is visually **above** the line (lower Y values, closer to the top of the screen).
* **Drawing from Right to Left:** Point A is Right, Point B is Left.
  * Stand at A, look at B: Your Left hand points **upward**.
  * 🟢 **Inside (+1 / ENTER)** is visually **above** the line (closer to the top of the screen).
  * 🔴 **Outside (-1 / LEAVE)** is visually **below** the line (closer to the bottom of the screen).

#### 2. Vertical Doorways
* **Drawing from Bottom to Top:** Point A is Bottom, Point B is Top.
  * Stand at A, look at B: Your Left hand points to the **left**.
  * 🟢 **Inside (+1 / ENTER)** is visually to the **Left** of the line (lower X values).
  * 🔴 **Outside (-1 / LEAVE)** is visually to the **Right** of the line (higher X values).
* **Drawing from Top to Bottom:** Point A is Top, Point B is Bottom.
  * Stand at A, look at B: Your Left hand points to the **right**.
  * 🟢 **Inside (+1 / ENTER)** is visually to the **Right** of the line (higher X values).
  * 🔴 **Outside (-1 / LEAVE)** is visually to the **Left** of the line (lower X values).

---

### 3. Dual-Zone State Machine & Footprint Anchor Tracking
To prevent jitter and survive brief detection dropouts (especially in low-light / IR conditions), the tracker utilizes a **Dual-Zone State Machine** and **bottom-center footprint ground contact tracking**:
- **Dual-Zone Geometry:** The threshold line is bounded by an amber **Threshold Zone** (defined by `tripwire_dead_zone_width`) separating the **Outside Zone (-1)** and **Inside Zone (+1)**.
- **Footprint Anchor (`tracker_point="bottom_center"`):** Tracks the bottom-center point of the bounding box `(cx, y2)` rather than the centroid `(cx, cy)`. Floor contact points are physically stable and invariant to torso silhouette fluctuation and cast shadows under directional lighting.
- **Spatial-Temporal Track Stitching (`track_stitching=true`):** If ByteTrack drops a track for 1–2 frames directly in the doorway due to motion blur or low IR contrast, newly spawned tracks within the threshold window (`track_stitching_max_frames` and `track_stitching_max_dist`) are seamlessly stitched to the original track's zone origin, guaranteeing reliable event registration across fragmented tracks.

---

## 🚀 Installation & Setup

### 1. Prerequisites
- Linux Server with Python 3.10+ and Docker.
- A local RTSP stream from your Nest Camera using a WebRTC-to-RTSP bridge (e.g., **Scrypted** or **go2rtc**).

### 2. Install Dependencies
```bash
cd sources/mrazza/cctv-home-occupancy
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Run Unit and Integration Tests
To make sure all tracking math, state engines, and API endpoints function perfectly:
```bash
PYTHONPATH=src pytest
```

---

## ⚙️ Configuration

The system is highly configurable. You can specify settings via a JSON configuration file (e.g., `config.json`) and/or individual environment variables.

### Precedence Order
1. **Environment Variables**: Individual environment variables (e.g., `CCTV_RTSP_URL`) override JSON configuration and default values.
2. **JSON Config File**: Values loaded from `config.json` (or the path defined by the `CCTV_CONFIG_PATH` environment variable) override defaults.
3. **Defaults**: Standard fallback configurations defined in [src/config.py](src/config.py).

---

### Configuration Options Reference

#### 🎥 Video & Stream Settings

| JSON Key | Env Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `rtsp_url` | `CCTV_RTSP_URL` | `rtsp://localhost:8554/nest-cam` | RTSP URL for the camera stream. |
| `fps_limit` | `CCTV_FPS_LIMIT` | `10` | Target frames per second to process. |
| `video_buffer_size` | `CCTV_VIDEO_BUFFER_SIZE` | `1` | Size of the OpenCV `VideoCapture` buffer queue. |

#### 🧠 YOLO & Tracking Settings

| JSON Key | Env Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `model_name` | `CCTV_MODEL_NAME` | `yolov8n.pt` | YOLO model configuration name or local `.pt` path. |
| `yolo_imgsz` | `CCTV_YOLO_IMGSZ` | `640` | Image size (resolution) for YOLO inference. |
| `yolo_device` | `CCTV_YOLO_DEVICE` | `null` | Device to run YOLO model on (e.g., `'cpu'`, `'cuda'`, `'0'`). |
| `tracker_confidence` | `CCTV_TRACKER_CONFIDENCE` | `0.1` | Minimum detection confidence threshold for YOLO person detections. |
| `track_buffer` | `CCTV_TRACK_BUFFER` | `30` | Number of frames to keep lost tracks alive before reassigning a new tracker ID. At 10 FPS, defaults to 3 seconds. |

#### 🏃 Motion Detection Settings (Fast Stage)

| JSON Key | Env Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `motion_threshold` | `CCTV_MOTION_THRESHOLD` | `0.005` | Fraction of changed pixels (0.0 to 1.0) to trigger motion state. |
| `motion_min_contour_area` | `CCTV_MIN_CONTOUR_AREA` | `500` | Minimum pixel area of a moving contour to trigger motion state. |
| `background_alpha` | `CCTV_BACKGROUND_ALPHA` | `0.05` | Accumulator update speed (alpha) for background subtraction. |
| `motion_cooldown_frames` | `CCTV_MOTION_COOLDOWN` | `150` | Number of idle frames before returning to the fast motion detection stage. |
| `motion_roi` | `CCTV_MOTION_ROI` | `null` | Region of interest for motion detection. Array of normalized coordinates, e.g. `[[x1,y1],[x2,y2],...]`. If `null`, uses full frame. |
| `motion_subtractor_type` | `CCTV_MOTION_SUBTRACTOR_TYPE` | `diff` | Background subtraction method: `'diff'` (running average) or `'mog2'` (Gaussian Mixture Model). |
| `motion_adaptive_threshold` | `CCTV_MOTION_ADAPTIVE_THRESHOLD` | `true` | Dynamically scale pixel differencing threshold and min contour area in low-light conditions. |
| `motion_detect_shadows` | `CCTV_MOTION_DETECT_SHADOWS` | `true` | Enable MOG2 shadow detection and filter out shadow pixels (`127`) so cast shadows and minor illumination changes do not trigger motion. |
| `motion_min_consecutive_frames` | `CCTV_MOTION_MIN_CONSECUTIVE_FRAMES` | `1` | Number of consecutive motion frames required to trigger motion (set to `2` to suppress single-frame glitches). |
| `motion_preroll_seconds` | `CCTV_MOTION_PREROLL_SECONDS` | `1.5` | Seconds of buffered pre-roll frames to replay through `ObjectTracker` on `IDLE -> ACTIVE` transition (`0.0` to disable). |

#### 🌙 Low-Light Pre-Processing & Telemetry Settings

| JSON Key | Env Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `low_light_enhancement` | `CCTV_LOW_LIGHT_ENHANCEMENT` | `false` | Enable automatic low-light image enhancement when average frame luminance is below threshold. |
| `low_light_threshold` | `CCTV_LOW_LIGHT_THRESHOLD` | `50.0` | Frame luminance threshold (0.0 to 255.0) below which low-light mode and sensitivity scaling activate. |
| `low_light_method` | `CCTV_LOW_LIGHT_METHOD` | `clahe` | Low-light enhancement algorithm: `'clahe'`, `'gamma'`, or `'both'`. |
| `clahe_clip_limit` | `CCTV_CLAHE_CLIP_LIMIT` | `2.0` | Contrast limit factor for CLAHE enhancement. |
| `clahe_grid_size` | `CCTV_CLAHE_GRID_SIZE` | `8` | Tile grid size ($N 	imes N$) for CLAHE histogram equalization. |
| `gamma_value` | `CCTV_GAMMA_VALUE` | `1.5` | Gamma factor ($> 0$) when gamma correction is active. |

#### 📼 Diagnostic Video Clip Recording Settings

| JSON Key | Env Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `diagnostic_clip_enabled` | `CCTV_DIAGNOSTIC_CLIP_ENABLED` | `false` | Whether to save short diagnostic video clips of detected crossing events. |
| `diagnostic_clip_dir` | `CCTV_DIAGNOSTIC_CLIP_DIR` | `diagnostics/clips` | Directory path where diagnostic video clips are stored. |
| `diagnostic_clip_duration` | `CCTV_DIAGNOSTIC_CLIP_DURATION` | `5` | Duration in seconds of pre-event diagnostic video clips. |
| `diagnostic_clip_post_seconds` | `CCTV_DIAGNOSTIC_CLIP_POST_SECONDS` | `0.0` | Additional seconds to capture after an event fires. |
| `diagnostic_clip_low_light_only` | `CCTV_DIAGNOSTIC_CLIP_LOW_LIGHT_ONLY` | `true` | Only record diagnostic video clips when ambient frame luminance $< \text{threshold}$. |
| `near_miss_clip_enabled` | `CCTV_NEAR_MISS_CLIP_ENABLED` | `false` | Save diagnostic clips + trajectory JSON when an ROI track expires without firing an event. |
| `near_miss_clip_dir` | `CCTV_NEAR_MISS_CLIP_DIR` | `diagnostics/near_miss` | Directory path for near-miss clips and metadata JSON. |
| `near_miss_min_frames` | `CCTV_NEAR_MISS_MIN_FRAMES` | `8` | Minimum tracked frames for an unmatched track to qualify as a near-miss. |
| `near_miss_cooldown_seconds` | `CCTV_NEAR_MISS_COOLDOWN_SECONDS` | `30.0` | Minimum seconds between consecutive near-miss clip captures. |
| `rtsp_transport` | `CCTV_RTSP_TRANSPORT` | `"tcp"` | FFmpeg RTSP transport hint (`"tcp"`, `"udp"`, or `null`). |

#### 📐 Tripwire & Line-Crossing Settings

| JSON Key | Env Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `tripwire_line` | `CCTV_TRIPWIRE_LINE` | `[[0.2, 0.5], [0.8, 0.5]]` | Coordinates of the tripwire line segment `[[x1, y1], [x2, y2]]` normalized between `0.0` and `1.0`. |
| `tripwire_dead_zone_width` | `CCTV_DEAD_ZONE_WIDTH` | `0.05` | Width of the hysteresis dead zone around the tripwire, as a fraction of frame height. |
| `tripwire_strict_segment` | `CCTV_TRIPWIRE_STRICT_SEGMENT` | `false` | If `true`, requires the centroid projection to fall strictly within the tripwire line segment to register a crossing. |
| `tracker_point` | `CCTV_TRACKER_POINT` | `"bottom_center"` | Anchor point on bounding box for zone crossing: `"bottom_center"`, `"upper_torso"` (recommended when lower bodies/feet are occluded), or `"centroid"`. |
| `track_high_thresh` | `CCTV_TRACK_HIGH_THRESH` | `null` | BoT-SORT first-stage threshold (`max(tracker_confidence, 0.20)` when `null`). |
| `track_low_thresh` | `CCTV_TRACK_LOW_THRESH` | `null` | BoT-SORT second-stage threshold (`min(0.10, tracker_confidence)` when `null`). |
| `new_track_thresh` | `CCTV_NEW_TRACK_THRESH` | `null` | BoT-SORT new-track init threshold (`max(tracker_confidence, 0.20)` when `null`). |
| `track_match_thresh` | `CCTV_TRACK_MATCH_THRESH` | `0.8` | BoT-SORT association matching threshold. |
| `detection_roi` | `CCTV_DETECTION_ROI` | `null` | Optional normalized crop rectangle `[x1, y1, x2, y2]` applied before YOLO inference to exclude irrelevant background areas. |
| `tracking_roi` | `CCTV_TRACKING_ROI` | `null` | Optional normalized polygon `[[x, y], ...]` filtering which tracks enter the crossing state machine. |
| `min_person_height_frac` | `CCTV_MIN_PERSON_HEIGHT_FRAC` | `0.0` | Minimum bounding box height fraction of frame height to accept a detection. |
| `detection_containment_threshold` | `CCTV_DETECTION_CONTAINMENT_THRESHOLD` | `0.75` | Intersection-over-Min-Area (IoM) threshold for suppressing nested duplicate person boxes before tracking (`<= 0.0` or `>= 1.0` disables suppression). |
| `min_track_frames` | `CCTV_MIN_TRACK_FRAMES` | `1` | Minimum frames a track must be observed before triggering a crossing event. |
| `crossing_cooldown_frames` | `CCTV_CROSSING_COOLDOWN_FRAMES` | `15` | Minimum frames before the same track ID can emit another crossing event. |
| `crossing_mode` | `CCTV_CROSSING_MODE` | `"dual_zone"` | Crossing engine: `"dual_zone"` (tripwire + dead zone) or `"doorway_corridor"` (zone & trajectory state machine with `PORCH_VISIT`). |
| `approach_zone` | `CCTV_APPROACH_ZONE` | `null` | Normalized polygon for the exterior approach zone in `"doorway_corridor"` mode. |
| `doorway_zone` | `CCTV_DOORWAY_ZONE` | `null` | Normalized polygon for the doorway/entryway zone in `"doorway_corridor"` mode. |
| `porch_visit_enabled` | `CCTV_PORCH_VISIT_ENABLED` | `true` | In `"doorway_corridor"` mode, classify brief `APPROACH -> DOORWAY -> APPROACH` turnarounds as `PORCH_VISIT` (0 occupancy change). |
| `doorway_vanish_frames` | `CCTV_DOORWAY_VANISH_FRAMES` | `20` | Frames absent in/near the doorway before confirming an `ENTER` event in `"doorway_corridor"` mode. |
| `doorway_emergence_enabled` | `CCTV_DOORWAY_EMERGENCE_ENABLED` | `true` | In `"doorway_corridor"` mode, infer `LEAVE` when a track emerges from the doorway moving toward approach. |
| `track_stitching` | `CCTV_TRACK_STITCHING` | `true` | Whether to stitch fragmented track IDs across the threshold zone (velocity-extrapolated bipartite matching via `lap`). |
| `track_stitching_max_frames` | `CCTV_TRACK_STITCHING_MAX_FRAMES` | `30` | Maximum frame gap to stitch dropped tracks across the threshold. |
| `track_stitching_max_dist` | `CCTV_TRACK_STITCHING_MAX_DIST` | `120.0` | Maximum Euclidean pixel distance between dropped track and new track to stitch. |
| `low_light_denoise_prefilter` | `CCTV_LOW_LIGHT_DENOISE_PREFILTER` | `true` | Apply 3x3 Gaussian pre-smoothing on luminance channel to prevent sensor grain amplification before CLAHE. |

#### 🌐 API Server & Stream Control Settings

| JSON Key | Env Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `host` | `CCTV_HOST` | `0.0.0.0` | IP address to bind the API server. |
| `port` | `CCTV_PORT` | `8000` | Port to bind the API server. |
| `trigger_mode` | `CCTV_TRIGGER_MODE` | `continuous` | Trigger mode: `'continuous'` (processing active) or `'event'` (keeps YOLO/ByteTrack stream active after trigger event). |
| `event_stream_duration` | `CCTV_EVENT_STREAM_DURATION` | `45` | Duration in seconds to keep stream active after a trigger event in `'event'` trigger mode. |

#### 📝 Logging, Database, & Storage Settings

| JSON Key | Env Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `log_level` | `CCTV_LOG_LEVEL` | `INFO` | Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL). |
| `log_file` | `CCTV_LOG_FILE` | `logs/cctv.log` | Path to rotating log file. Use `null` or empty to disable file logging. |
| `log_max_bytes` | `CCTV_LOG_MAX_BYTES` | `10485760` | Maximum size in bytes per rotating log file (default 10 MB). |
| `log_backup_count` | `CCTV_LOG_BACKUP_COUNT` | `5` | Number of rotated backup log files to retain. |
| `db_path` | `CCTV_DB_PATH` | `db/presence.db` | Path to SQLite presence database file (WAL mode enabled automatically). |
| `snapshot_dir` | `CCTV_SNAPSHOT_DIR` | `snapshots` | Directory path where face/body crops are stored. |

#### 🔗 Webhook Settings

| JSON Key | Env Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `webhook_urls` | `CCTV_WEBHOOK_URLS` | `[]` | List/Array of webhook URLs (or comma-separated list/JSON array via Env) to trigger on events. |
| `webhook_timeout` | `CCTV_WEBHOOK_TIMEOUT` | `5` | Timeout in seconds for webhook requests. |

---

## 🏃 Running the Application

To start both the API server and the background camera-monitoring pipeline:
```bash
source venv/bin/activate
python run.py --rtsp "rtsp://localhost:8554/nest-cam"
```

### CLI Arguments for `run.py`

You can customize the daemon at startup using the following command-line flags:

* `--rtsp`: RTSP stream URL (overrides `CCTV_RTSP_URL`).
* `--tripwire`: Overrides the tripwire line segment. Accepts a JSON array `[[x1,y1],[x2,y2]]` or a comma-separated list of 4 floats `x1,y1,x2,y2`.
* `--roi`: Overrides the motion ROI polygon. Accepts a JSON array of coordinate pairs `[[x1,y1],[x2,y2],...]` or a comma-separated list of floats `x1,y1,x2,y2,...`.
* `--model`: YOLO model name or local path (overrides `CCTV_MODEL_NAME`).
* `--host`: Host to bind the FastAPI server to (overrides `CCTV_HOST`).
* `--port`: Port to bind the FastAPI server to (overrides `CCTV_PORT`).
* `--no-api`: Starts the stream-monitoring pipeline thread but disables the FastAPI web server.
* `--no-pipeline`: Starts the FastAPI web server but disables the background stream-monitoring pipeline.

### Event Webhooks

When a tripwire crossing event is detected, the pipeline automatically sends asynchronous `HTTP POST` requests to the configured `webhook_urls`.

The webhook payload has the following structure:
```json
{
  "event_id": 12,
  "event_type": "ENTER",
  "tracker_id": 3,
  "confidence": 0.94,
  "snapshot_path": "snapshots/enter_id3_20260526_173000_123456.jpg",
  "is_someone_home": true,
  "current_occupancy": 1,
  "timestamp": "2026-05-26T17:30:00.123456"
}
```

If any configured webhook fails (due to connection timeout, DNS resolution issues, or returning a non-2xx status code), the failure is caught and logged, allowing other webhooks and the main tracking pipeline to continue unimpeded.

### API Endpoints
* **Get Current Status**: `GET http://localhost:8000/status`
  * Returns: `{"is_someone_home": true, "current_occupancy": 1, "last_updated": "..."}`
* **Fetch Recent Events**: `GET http://localhost:8000/events?limit=10`
* **Manual Override/Reset**: `POST http://localhost:8000/reset`
  * Body: `{"is_someone_home": false, "current_occupancy": 0}`
* **Fetch Event Snapshots**: Files can be served directly from `/snapshots/...` (e.g., `http://localhost:8000/snapshots/enter_id9_20260522_210145_390123.jpg`).

---

## 🛠 Calibration & Debugging Utilities

The repository provides two OpenCV-based graphical utilities to help calibrate tripwires/regions of interest and visualize YOLO tracking behavior in real-time.

> [!NOTE]
> Since these tools use OpenCV GUI features (`cv2.imshow`), they must be run in a desktop environment or a system with X11 forwarding enabled. They will not function on headless environments without a display server.

### 1. Calibration Tool (`calibrate.py`)

[calibrate.py](calibrate.py) allows you to visually draw and configure the tripwire line segment or the motion detection Region of Interest (ROI) polygon directly on a camera stream frame.

#### Usage
To calibrate the **tripwire line**:
```bash
python calibrate.py --rtsp "rtsp://localhost:8554/nest-cam" --mode tripwire
```

To calibrate the **motion ROI polygon**:
```bash
python calibrate.py --rtsp "rtsp://localhost:8554/nest-cam" --mode roi
```

#### Controls
* **Left Click**: Place Point A and B (in `tripwire` mode) or vertices (in `roi` mode).
* **[Enter]**: Close the polygon (in `roi` mode, requires at least 3 vertices).
* **[S]**: Save the coordinates directly to `config.json` under `tripwire_line` or `motion_roi` as normalized coordinates.
* **[R]**: Reset the current drawing.
* **[Q] or [ESC]**: Quit the calibration tool without saving.

---

### 2. Tracker Visualization Utility (`visualize_tracker.py`)

[visualize_tracker.py](visualize_tracker.py) is a real-time visualization tool that displays the YOLO bounding boxes, active tracking IDs, centroid history paths, tripwire lines, dead zones, and motion ROI polygons. It includes a comprehensive sidebar HUD showing live performance metrics.

#### Usage
```bash
python visualize_tracker.py --rtsp "rtsp://localhost:8554/nest-cam"
```
You can also run it against offline video files (e.g., for testing and development):
```bash
python visualize_tracker.py --rtsp "path/to/test_video.mp4"
```

#### CLI Options
* `--rtsp`: RTSP stream URL or path to offline video file (defaults to `CCTV_RTSP_URL`).
* `--model`: YOLO model name or path to a local `.pt` weight file (defaults to `CCTV_MODEL_NAME`).
* `--conf`: Confidence threshold for detections (defaults to `tracker_confidence`).
* `--track-buffer`: Frame limit to keep lost tracks alive (defaults to `track_buffer`).
* `--config`: Path to the config JSON file to use or live-reload (defaults to `config.json`).

#### Real-time Keyboard Shortcuts
* **[P]**: Pause / Resume video playback.
* **[R]**: Reset the object tracker's active states and history trails.
* **[L]**: Live-reload parameters (like tripwire positions, thresholds) directly from `config.json` without restarting the script.
* **[M]**: Toggle visibility of the Motion ROI layer.
* **[T]**: Toggle visibility of the Tripwire & Dead Zone layers.
* **[H]**: Toggle visibility of the historical centroid trail layers.
* **[Q] or [ESC]**: Quit the utility.

---

### 3. Offline Evaluation Benchmark (`tools/evaluate_clips.py`)

Replay recorded diagnostic clips through different models, ROI crops, anchor points, and crossing engines to measure recall, false/extra events, track noise, and CPU inference latency:
```bash
python tools/evaluate_clips.py --config config.json --manifest benchmarks/manifest.json --mode all
```

---

## 💬 Mattermost Integration

To let users ask *"Is there anyone in the house?"* inside Mattermost:

1. Go to **Mattermost System Console > Integrations > Slash Commands**.
2. Create a new command (e.g. `/whoshome`).
3. Set the **Request URL** to `http://<your-linux-server-ip>:8000/status` (or use a reverse proxy like Nginx with Auth).
4. Implement a lightweight middleware/webhook handler or configure your command to parse the FastAPI response and output a friendly markdown message:
   ```markdown
   🟢 **Someone is home.**
   * **Current occupancy:** 1 occupant(s)
   * **Last transition:** Detected at 2026-05-22 21:01
   ```
