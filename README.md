# Facial Expression Sonifier p(y)ourdata

This project generates sound based of user facial expressions using midiapipe, openCV and RAVE. 

Project overview:
- Webcam capture with OpenCV.
- Face landmark tracking through either MediaPipe FaceMesh or MediaPipe Tasks Face Landmarker.
- Feature extraction for mouth openness, mouth width, smile curve, eye openness, brow raise, brow furrow, jaw drop, head tilt, head turn, and motion.
- A 4-dimensional semantic latent mapping that adapts to the loaded RAVE model's latent width.
- TorchScript RAVE decoding from the selected model.
- Real-time audio output using `sounddevice`.
- HUD showing the active expression, features, and current model.

## RAVE model:

The recommmended model with the most interesting results is sol_full, due to it's size it's not included in the repo but you can download it in the command line

```bash
python scripts/download_rave_models.py sol_full
```

## Running

```bash
python main.py
```

### Dependencies

The project needs these packages:

- `opencv-python` / `cv2`
- `mediapipe`
- `numpy`
- `sounddevice`
- `torch`


They are all included in the requirement and downloaded when you run `install -r requirements.txt` .

A virtual environment is recommended for for the dependecies

```bash
python main.py
```

You can disable audio output:

```bash
conda run -n mlcp python main.py --no-audio
```

## Trying RAVE models

You can also download any of the other official models included in the catalog.

## Project layout

- `main.py`: comand line entrypoint.
- `models/mediapipe/`: auto-downloaded MediaPipe task model for the Tasks fallback backend.
- `sonifier/features.py`: landmark geometry and feature extraction.
- `sonifier/classifier.py`: hardcoded rule-based facial expression classification.
- `sonifier/latent.py`: facial-expression-to-latent mapping.
- `sonifier/rave.py`: TorchScript RAVE loading and decoding.
- `sonifier/audio.py`: real-time audio stream and buffering.
- `sonifier/app.py`: live webcam loop and overlay rendering.
- `scripts/download_rave_models.py`: model downloader.