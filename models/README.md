# Models

These run in the browser through onnxruntime-web and handle drawn
characters. (The photo models are loaded from Google's MediaPipe CDN.)

| File | What it does | Source | Licence |
|---|---|---|---|
| `anime_face.onnx` | Finds drawn faces (YOLOv8n) | `deepghs/anime_face_detection`, `face_detect_v1.4_n` on Hugging Face | MIT |
| `anime_real.onnx` | Tells a drawing from a photograph | `deepghs/anime_real_cls`, `mobilenetv3_v1.4_dist` on Hugging Face | OpenRAIL |
| `anime_landmarks.onnx` | 24 facial landmarks on a drawn face | `kanosawa/anime_face_landmark_detection` on GitHub, checkpoint `checkpoint_landmark_191116.pth` converted to ONNX | see the source repository |
| `u2netp.onnx` | Cuts the character out of the background | U2-Net (small), as distributed with `danielgatis/rembg` | Apache-2.0 |

## Photo models (`photo/`)

Google MediaPipe models (Apache-2.0), copied from the MediaPipe model
store: `selfie_multiclass.tflite` (clothes, hair and skin segmentation),
`face_landmarker.task` (face mesh), `face_detector.tflite` (BlazeFace) and
`pose_landmarker_lite.task`.

## Libraries (`../vendor/`)

- `mediapipe/`: `@mediapipe/tasks-vision` 0.10.14 (Apache-2.0)
- `ort/`: `onnxruntime-web` 1.16.3 (MIT)
