# Eye-Controlled Virtual Mouse with Voice Typing

A hands-free accessibility tool that controls the cursor through real-time eye and gaze tracking
and enters text through speech-to-text, for users with limited mobility.

**Tech:** Python, OpenCV, MediaPipe, Speech Recognition

## How it works
1. MediaPipe Face Landmarker (a pretrained model) finds eye and iris points.
2. A 9-dot calibration fits a least-squares map from iris position to screen position.
3. Exponential smoothing reduces cursor jitter.
4. A blink held for 0.4 to 1.5 seconds clicks.
5. Speech recognition runs in a background thread.

## Run
```bash
pip install -r requirements.txt
python main.py
python evaluate.py   # measure voice command accuracy
```

## Voice commands
`type <text>`, `click`, `double click`, `right click`, `enter`, `delete`,
`scroll up`, `scroll down`, `stop listening`

## Stop
Press Q or Esc in the preview window, or push the physical mouse into a screen corner.

## Limitations
- Webcam gaze tracking is approximate; keep your head still and recalibrate if it drifts.
- Best for large targets, in good light.
- Voice uses Google's web speech service, so audio is sent online.
