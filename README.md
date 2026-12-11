# Panda Run — browser version

This is a static-browser port of the Python/Gradio Panda Run app. MediaPipe hand tracking and TensorFlow.js inference run in the visitor's browser. The webcam frames are not sent to a backend.

## 1. Required original files

Copy these files from your Python project:

- `saved_model/model.keras`
- `saved_model/class_map.json`
- `mediapipe_model/hand_landmarker.task`

The `.keras` file is converted to TensorFlow.js format; the class map and MediaPipe task file are copied unchanged.

## 2. Convert the Keras classifier to TensorFlow.js

Do this in a separate Python environment. TensorFlow.js conversion can be sensitive to TensorFlow/Keras versions. Start with:

```bash
python -m venv tfjs-convert-env
source tfjs-convert-env/bin/activate       # Windows: tfjs-convert-env\Scripts\activate
python -m pip install --upgrade pip
pip install tensorflow tensorflowjs
```

From the root of your original Python project:

```bash
mkdir -p panda-run-browser/models/gesture
tensorflowjs_converter \
  --input_format=keras \
  saved_model/model.keras \
  panda-run-browser/models/gesture/
```

The output directory should contain `model.json` and one or more `.bin` weight-shard files.

If conversion fails with a Keras 3 compatibility error, do not alter or retrain the model. Use a separate compatible conversion environment (commonly TensorFlow 2.15 / Keras 2.15 with a matching tensorflowjs release), or share the exact error so the environment can be pinned correctly.

## 3. Copy the other model assets

```bash
cp saved_model/class_map.json panda-run-browser/models/class_map.json
cp mediapipe_model/hand_landmarker.task panda-run-browser/models/hand_landmarker.task
```

Expected structure:

```text
panda-run-browser/
├── index.html
├── style.css
├── app.js
└── models/
    ├── class_map.json
    ├── hand_landmarker.task
    └── gesture/
        ├── model.json
        └── group1-shard*.bin
```

Important: `class_map.json` must map numeric output indices to the exact labels used during training, for example:

```json
{
  "0": "fist",
  "1": "index",
  "2": "open",
  "3": "peace",
  "4": "thumsup"
}
```

Use your actual file, not this example, if the order differs.

## 4. Run locally

Browsers generally require a secure context for webcam access. `localhost` is allowed.

```bash
cd panda-run-browser
python -m http.server 8000
```

Open:

```text
http://localhost:8000
```

Click **Enable camera & start** and allow camera access.

Do not open `index.html` directly with `file://`; use the local HTTP server.

## 5. Test checklist

- Model loading completes without errors.
- Camera permission works.
- The hand is detected in good lighting.
- Open palm is classified as `open` and starts/jumps.
- Fist is classified as `fist` and ducks.
- The gesture labels/confidence look similar to the Python app.

The JS app preserves the original 63-value feature vector and class-index lookup. It uses a simplified Canvas redraw of the game rather than a pixel-identical port of the original OpenCV renderer. Verify gesture predictions before tuning game physics.

## 6. Publish on GitHub Pages (after local testing)

1. Create a GitHub repository, e.g. `panda-run`.
2. Upload the contents of this folder to the repository root (not the parent folder).
3. In GitHub, open **Settings → Pages**.
4. Under **Build and deployment**, choose **Deploy from a branch**.
5. Select branch `main` and folder `/ (root)`, then Save.
6. Wait for the deployment URL shown on the Pages settings screen.

GitHub Pages serves static files over HTTPS, which supports webcam access after the visitor grants permission.

## Notes

- No Python server is needed after conversion.
- The first page load downloads TensorFlow.js, the MediaPipe runtime, the hand-landmarker task file and classifier weights.
- Keep the model files in the repository only if their size is within GitHub's limits. GitHub blocks individual files over 100 MB. If your model is large, use Git LFS or a static model host and update the URLs in `app.js`.
- Browser inference speed depends on the visitor's CPU/GPU and browser.
- The browser version has no server-side cold start, but low-end devices may still run inference slowly.
