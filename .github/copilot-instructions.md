# Copilot / AI Agent Instructions for ObjectDetection

This repository is a small Rust command-line object detection demo using an ONNX YOLOv8 model and the `ort` crate. Keep instructions concise and actionable — apply changes directly to `src/main.rs` and `models/` unless asked to refactor.

- **Project entrypoint:** `src/main.rs` — single-file CLI app. Key helper functions: `preprocess_image`, `decode_yolov8`, `non_max_suppression`, `iou`.
- **Model file:** `models/yolov8n.onnx` — loaded with `Session::commit_from_file("models/yolov8n.onnx")`.
- **Important constants:** `COCO_CLASSES` (80 labels) and expected output shape `[1, 84, N]` (enforced in `decode_yolov8`).

- **Build / Run:**
  - Build: `cargo build --release` (or `cargo build` for debug).
  - Run: `cargo run -- <IMAGE_PATH>` — example: `cargo run -- test.jpg`.
  - Output: annotated image written as `output.jpg` in CWD.

- **Dependencies / runtime notes:**
  - `Cargo.toml` uses `ort = { version = "2.0.0-rc.10", features = ["download-binaries", "ndarray"] }`. The `download-binaries` feature ensures ONNX Runtime binaries are fetched automatically but may require native toolchains on Windows (Visual C++ build tools) for some builds.
  - Model input pipeline resizes input to 640x640 (`img.resize_exact(640, 640, FilterType::Nearest)`), then converts to an `Array4<f32>` with shape `(1, 3, 640, 640)`.

- **Inferencing details to preserve when editing:**
  - Session is created with `GraphOptimizationLevel::Level3`.
  - Input name used: `"images"` (passed via `inputs!` macro).
  - Output key expected: `"output0"` (extracted from `SessionOutputs`).
  - Detection thresholds live in `main.rs`: `decode_yolov8(&output, 0.5, 0.45)` — change these numbers when tuning.

- **Patterns & conventions in this repo:**
  - Minimal, explicit error handling via `anyhow::Result` and `Context` for CLI-friendly messages.
  - No external config files — parameters are hard-coded in `main.rs`. When adding features, prefer small, explicit CLI args (use `env::args()` or add `clap`) and document defaults here.
  - Image saving uses `image`/`imageproc` crates; drawing uses `draw_hollow_rect_mut`.

- **When modifying model-related code:**
  - Update the shape checks in `decode_yolov8` if model output format changes. The code currently expects `ch == 84` (4 bbox + 80 classes).
  - Keep `COCO_CLASSES` aligned with the model's class ordering.

- **Troubleshooting tips (from code observations):**
  - If run fails to load the model, check `models/yolov8n.onnx` exists and is compatible. `ort` may also fail if native runtime binaries are missing.
  - If detections are empty, try lowering the confidence threshold in the `decode_yolov8` call.

If anything above is unclear or you want the instructions expanded (e.g., add CI steps, Windows-specific runtime setup, or recommended refactors), tell me which area to expand and I will iterate.
