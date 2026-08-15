# Gesture Meme Booth

Gesture Meme Booth is an interactive Python computer-vision photo booth. It uses
a webcam, MediaPipe, and OpenCV to recognize hand and facial gestures, match them
with animated meme reactions, automatically capture the composed result, and
optionally generate a QR code for cloud sharing.

## Features

- Real-time webcam processing with OpenCV
- Hand-gesture recognition using MediaPipe Tasks
- Facial-expression and landmark-based reactions
- Animated GIF or image overlays matched to detected gestures
- Gesture stability checks, capture countdown, and cooldown protection
- Automatic photo composition and local capture
- Capture preview with redo and QR-sharing controls
- Optional Cloudinary upload with background processing
- QR-code generation for quickly opening a captured image on a phone
- Automatic MediaPipe gesture-model download on first run
- Self-generated placeholder animations when custom meme assets are absent

## Recognized reactions

The booth supports reaction mappings such as thumbs up, peace sign, fist, shaka,
heart pose, happy expression, side-eye, tongue gesture, respect pose, and a
default idle state.

## Technology

- Python
- OpenCV
- MediaPipe
- Pillow
- NumPy
- ImageIO
- Cloudinary (optional)
- QRCode/Pillow (optional sharing)

## Setup

Python 3.10–3.12 and a webcam are recommended.

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

On macOS or Linux, activate the environment with:

```bash
source venv/bin/activate
```

The MediaPipe gesture-recognition model is downloaded automatically into
`models/` on first use.

## Meme assets

Place your own licensed GIF, PNG, JPG, or JPEG files in `gifs/`. Expected base
names include:

```text
thumbs_up
peace_cat
fist
scuba_cat
shaka_cat
sideeye_dog
tongue_dog
happy_cat
heart_cat
cat_respect
default
```

If an asset is missing, the app creates a simple animated placeholder so the
project remains runnable without third-party meme files.

## Optional Cloudinary and QR sharing

Copy `.env.example` values into your environment and provide your own Cloudinary
credentials:

```text
CLOUDINARY_CLOUD_NAME
CLOUDINARY_API_KEY
CLOUDINARY_API_SECRET
CLOUDINARY_FOLDER
```

The application runs without Cloudinary; cloud upload and shareable QR codes are
simply unavailable until those variables are configured. Never commit real API
credentials or generated captures.

## Privacy

Webcam frames are processed locally. Captures are written to `outputs/`, which is
excluded from Git. A capture is uploaded only when Cloudinary is configured and
the user activates the QR upload control.

## Screenshots

Add privacy-reviewed screenshots or demo media to `screenshots/` for a visual
portfolio preview. Avoid publishing identifiable faces without permission.

## Author

Developed by Puteri as a computer-vision project.

