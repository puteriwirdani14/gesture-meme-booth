import os
import time
import threading
import ctypes
from collections import defaultdict, deque
from datetime import datetime
import urllib.request

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageSequence
import mediapipe as mp

try:
    import cloudinary
    import cloudinary.uploader
except ImportError:
    cloudinary = None

try:
    import qrcode
except ImportError:
    qrcode = None

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
GESTURE_RECOGNIZER_FILENAME = 'gesture_recognizer.task'
GESTURE_RECOGNIZER_URL = 'https://storage.googleapis.com/mediapipe-assets/gesture_recognizer.task'
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'outputs')
CLOUDINARY_FOLDER = os.environ.get('CLOUDINARY_FOLDER', 'gesture_meme_booth')
AUTO_CAPTURE_DELAY = 1.2
CAPTURE_COOLDOWN = 7.0
GLOBAL_GIF_SPEED_MULTIPLIER = 0.20
CAPTURE_FRAME_RULES = {
    'peace_cat': 0.88,
}


def ensure_gifs(dirpath):
    """Create a `gifs/` folder and simple placeholder GIFs if they don't exist.
    This keeps the project self-contained for testing; replace these with real
    memes later by placing files in the `gifs/` folder with the same names.
    """
    os.makedirs(dirpath, exist_ok=True)
    names = [
        "thumbs_up.gif",
        "peace_cat.gif",
        "fist.gif",
        "scuba_cat.gif",
        "shaka_cat.gif",
        "sideeye_dog.gif",
        "tongue_dog.gif",
        "happy_cat.gif",
        "heart_cat.gif",
        "cat_respect.gif",
        "default.gif",
    ]
    extensions = ['.gif', '.png', '.jpg', '.jpeg']
    for name in names:
        base = os.path.splitext(name)[0]
        # If any variant (gif/png/jpg) exists, do not create a placeholder
        found = False
        for ext in extensions:
            candidate = os.path.join(dirpath, base + ext)
            if os.path.exists(candidate):
                found = True
                break
        if not found:
            path = os.path.join(dirpath, name)
            create_placeholder_gif(path, base.replace('_', ' ').title())


def create_placeholder_gif(path, label):
    """Create a tiny animated GIF with the given label (simple 3-frame animation).
    """
    frames = []
    w, h = 320, 320
    colors = [(200, 230, 255), (220, 255, 220), (255, 240, 220)]
    font = None
    try:
        font = ImageFont.truetype("arial.ttf", 24)
    except Exception:
        font = ImageFont.load_default()

    for i, c in enumerate(colors):
        img = Image.new("RGB", (w, h), c)
        d = ImageDraw.Draw(img)
        text = f"{label}"
        # Use textbbox for newer Pillow versions instead of textsize
        bbox = d.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        d.text(((w - tw) / 2, (h - th) / 2), text, fill=(20, 20, 20), font=font)
        # small bouncing circle to imply animation
        r = 20 + i * 6
        cx = int(w * 0.5)
        cy = int(h * 0.75 - i * 8)
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(255, 200, 80))
        frames.append(img)

    frames[0].save(path, save_all=True, append_images=frames[1:], duration=200, loop=0)


def load_gif_frames_with_delays(path, target_h):
    """Load media frames and per-frame delays from `path`.
    Returns OpenCV BGR frames and frame delays in seconds.
    """
    # Open the file with PIL. If it's an animated GIF, iterate frames.
    pil_img = Image.open(path)
    frames = []
    delays = []
    try:
        is_animated = getattr(pil_img, 'is_animated', False)
    except Exception:
        is_animated = False

    if is_animated and getattr(pil_img, 'n_frames', 1) > 1:
        for frame in ImageSequence.Iterator(pil_img):
            frame_rgb = frame.convert("RGB")
            # maintain aspect ratio
            w = int(frame_rgb.width * (target_h / frame_rgb.height))
            resized = frame_rgb.resize((w, target_h))
            arr = np.array(resized)[:, :, ::-1].copy()  # RGB->BGR
            frames.append(arr)
            duration_ms = frame.info.get('duration', pil_img.info.get('duration', 120))
            delays.append(max(duration_ms / 1000.0, 0.01))
    else:
        # Single-frame image (PNG/JPG or single-frame GIF)
        frame_rgb = pil_img.convert("RGB")
        w = int(frame_rgb.width * (target_h / frame_rgb.height))
        resized = frame_rgb.resize((w, target_h))
        arr = np.array(resized)[:, :, ::-1].copy()
        frames.append(arr)
        delays.append(0.12)

    if not frames:
        frames = [np.zeros((target_h, target_h, 3), dtype=np.uint8)]
        delays = [0.12]
    return frames, delays


def load_gif_frames(path, target_h):
    """Load media frames from `path` and resize them to match target height."""
    frames, _ = load_gif_frames_with_delays(path, target_h)
    return frames


def speed_up_delays(delays, multiplier):
    """Return shorter frame delays to make a GIF play faster."""
    return [max(delay * multiplier, 0.01) for delay in delays]


def cloudinary_is_configured():
    """Return whether Cloudinary dependencies and credentials are available."""
    required_env = [
        'CLOUDINARY_CLOUD_NAME',
        'CLOUDINARY_API_KEY',
        'CLOUDINARY_API_SECRET',
    ]
    return cloudinary is not None and all(os.environ.get(name) for name in required_env)


def upload_to_cloudinary(image_path, gesture):
    """Upload a captured booth image and return its secure public URL."""
    if not cloudinary_is_configured():
        raise RuntimeError(
            'Cloudinary not configured. Set CLOUDINARY_CLOUD_NAME, '
            'CLOUDINARY_API_KEY, and CLOUDINARY_API_SECRET.'
        )

    cloudinary.config(
        cloud_name=os.environ['CLOUDINARY_CLOUD_NAME'],
        api_key=os.environ['CLOUDINARY_API_KEY'],
        api_secret=os.environ['CLOUDINARY_API_SECRET'],
        secure=True,
    )

    result = cloudinary.uploader.upload(
        image_path,
        folder=CLOUDINARY_FOLDER,
        resource_type='image',
        tags=['gesture_meme_booth', gesture],
    )
    return result['secure_url']


def make_qr_frame(url, size=220):
    """Create an OpenCV BGR QR-code image for a URL."""
    if qrcode is None:
        return None

    qr = qrcode.QRCode(
        version=1,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=8,
        border=2,
    )
    qr.add_data(url)
    qr.make(fit=True)
    image = qr.make_image(fill_color='black', back_color='white').convert('RGB')
    image = image.resize((size, size))
    return np.array(image)[:, :, ::-1].copy()


def draw_qr_panel(canvas, qr_frame, status_text, url_text='', button_state=None):
    """Draw upload status and a QR code onto the booth canvas."""
    panel_w = 270
    panel_h = 370 if qr_frame is not None else 150
    margin = 14
    x1 = max(canvas.shape[1] - panel_w - margin, 0)
    y1 = max(canvas.shape[0] - panel_h - margin, 0)
    x2 = canvas.shape[1] - margin
    y2 = canvas.shape[0] - margin

    overlay = canvas.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 255, 255), -1)
    cv2.addWeighted(overlay, 0.92, canvas, 0.08, 0, canvas)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (80, 80, 80), 1)

    cv2.putText(
        canvas,
        status_text[:30],
        (x1 + 12, y1 + 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (30, 30, 30),
        2,
        cv2.LINE_AA,
    )

    if qr_frame is not None:
        qr_h, qr_w = qr_frame.shape[:2]
        qr_x = x1 + (panel_w - qr_w) // 2
        qr_y = y1 + 48
        canvas[qr_y:qr_y + qr_h, qr_x:qr_x + qr_w] = qr_frame
        cv2.putText(
            canvas,
            'Scan to get photo',
            (x1 + 45, min(qr_y + qr_h + 30, y2 - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (30, 30, 30),
            2,
            cv2.LINE_AA,
        )
    elif url_text:
        cv2.putText(
            canvas,
            url_text[:32],
            (x1 + 12, y1 + 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (30, 30, 30),
            1,
            cv2.LINE_AA,
        )

    button_x1 = x1 + 24
    button_y1 = y2 - 52
    button_x2 = x2 - 24
    button_y2 = y2 - 14
    cv2.rectangle(canvas, (button_x1, button_y1), (button_x2, button_y2), (255, 90, 120), -1)
    cv2.rectangle(canvas, (button_x1, button_y1), (button_x2, button_y2), (190, 45, 75), 2)
    cv2.putText(
        canvas,
        'NEXT VISITOR',
        (button_x1 + 34, button_y1 + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    if button_state is not None:
        button_state['next_rect'] = (button_x1, button_y1, button_x2, button_y2)


def draw_preview_panel(canvas, preview_frame, button_state=None):
    """Draw captured preview with QR and redo buttons."""
    if preview_frame is None:
        return

    margin = 18
    panel_w = min(520, canvas.shape[1] - 2 * margin)
    panel_h = min(420, canvas.shape[0] - 2 * margin)
    x1 = (canvas.shape[1] - panel_w) // 2
    y1 = (canvas.shape[0] - panel_h) // 2
    x2 = x1 + panel_w
    y2 = y1 + panel_h

    overlay = canvas.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 255, 255), -1)
    cv2.addWeighted(overlay, 0.94, canvas, 0.06, 0, canvas)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (70, 70, 70), 2)

    cv2.putText(
        canvas,
        'Preview',
        (x1 + 18, y1 + 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.82,
        (30, 30, 30),
        2,
        cv2.LINE_AA,
    )

    max_preview_w = panel_w - 40
    max_preview_h = panel_h - 112
    ph, pw = preview_frame.shape[:2]
    preview_scale = min(max_preview_w / pw, max_preview_h / ph)
    resized = cv2.resize(
        preview_frame,
        (max(int(pw * preview_scale), 1), max(int(ph * preview_scale), 1)),
    )
    rh, rw = resized.shape[:2]
    px = x1 + (panel_w - rw) // 2
    py = y1 + 52
    canvas[py:py + rh, px:px + rw] = resized

    redo_rect = (x1 + 30, y2 - 52, x1 + 220, y2 - 14)
    qr_rect = (x2 - 220, y2 - 52, x2 - 30, y2 - 14)

    cv2.rectangle(canvas, (redo_rect[0], redo_rect[1]), (redo_rect[2], redo_rect[3]), (230, 230, 230), -1)
    cv2.rectangle(canvas, (redo_rect[0], redo_rect[1]), (redo_rect[2], redo_rect[3]), (120, 120, 120), 2)
    cv2.putText(canvas, 'REDO', (redo_rect[0] + 62, redo_rect[1] + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (40, 40, 40), 2, cv2.LINE_AA)

    cv2.rectangle(canvas, (qr_rect[0], qr_rect[1]), (qr_rect[2], qr_rect[3]), (255, 90, 120), -1)
    cv2.rectangle(canvas, (qr_rect[0], qr_rect[1]), (qr_rect[2], qr_rect[3]), (190, 45, 75), 2)
    cv2.putText(canvas, 'GET QR', (qr_rect[0] + 53, qr_rect[1] + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)

    if button_state is not None:
        button_state['redo_rect'] = redo_rect
        button_state['qr_rect'] = qr_rect


def draw_countdown(canvas, number):
    """Draw a large countdown number before capture."""
    if number <= 0:
        return

    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (canvas.shape[1], canvas.shape[0]), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.34, canvas, 0.66, 0, canvas)
    text = str(number)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 4.2
    thickness = 9
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x = (canvas.shape[1] - tw) // 2
    y = (canvas.shape[0] + th) // 2
    cv2.putText(canvas, text, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def save_capture_image(canvas, gesture):
    """Save the current booth canvas to outputs and return the path."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f'{timestamp}_{gesture}.png'
    path = os.path.join(OUTPUT_DIR, filename)
    cv2.imwrite(path, canvas)
    return path


def start_cloudinary_upload(image_path, gesture, upload_state):
    """Upload a capture in the background and update shared upload state."""
    def worker():
        try:
            url = upload_to_cloudinary(image_path, gesture)
            qr_frame = make_qr_frame(url)
            upload_state.update({
                'status': 'QR ready',
                'url': url,
                'qr': qr_frame,
                'path': image_path,
                'is_uploading': False,
            })
            print(f'Uploaded capture: {url}')
        except Exception as exc:
            upload_state.update({
                'status': 'Upload failed',
                'url': '',
                'qr': None,
                'path': image_path,
                'is_uploading': False,
                'error': str(exc),
            })
            print(f'Upload failed for {image_path}: {exc}')

    upload_state.update({
        'status': 'Uploading...',
        'url': '',
        'qr': None,
        'path': image_path,
        'is_uploading': True,
        'error': '',
    })
    threading.Thread(target=worker, daemon=True).start()


def is_point_in_rect(x, y, rect):
    """Return whether a point is inside a rectangle tuple."""
    if rect is None:
        return False
    x1, y1, x2, y2 = rect
    return x1 <= x <= x2 and y1 <= y <= y2


def is_capture_frame_ready(gesture, frame_index, frame_count):
    """Return whether the current meme frame is a good capture moment."""
    target_progress = CAPTURE_FRAME_RULES.get(gesture)
    if target_progress is None or frame_count <= 1:
        return True

    progress = frame_index / max(frame_count - 1, 1)
    return progress >= target_progress


def get_screen_size(default=(1280, 720)):
    """Return primary screen size on Windows, with a safe fallback."""
    try:
        user32 = ctypes.windll.user32
        user32.SetProcessDPIAware()
        return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
    except Exception:
        return default


def fit_frame_to_screen(frame, screen_w, screen_h):
    """Resize frame to fill the screen with letterboxing if needed."""
    h, w = frame.shape[:2]
    scale = min(screen_w / w, screen_h / h)
    new_w = max(int(w * scale), 1)
    new_h = max(int(h * scale), 1)
    resized = cv2.resize(frame, (new_w, new_h))
    output = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)
    x = (screen_w - new_w) // 2
    y = (screen_h - new_h) // 2
    output[y:y + new_h, x:x + new_w] = resized
    return output, scale, x, y


def transform_rect(rect, scale, offset_x, offset_y):
    """Transform a rectangle from source canvas coords to fullscreen coords."""
    if rect is None:
        return None
    x1, y1, x2, y2 = rect
    return (
        int(x1 * scale + offset_x),
        int(y1 * scale + offset_y),
        int(x2 * scale + offset_x),
        int(y2 * scale + offset_y),
    )


def find_media_variant(path):
    """Return an existing file variant for the given path.

    e.g. if path is 'gifs/default.gif' and 'gifs/default.png' exists,
    return the png path. If none exists, return the original path.
    """
    if os.path.basename(path) == 'default.gif' and os.path.exists(path):
        return path

    # Prefer non-GIF static images (png/jpg) over GIF placeholders when
    # multiple variants exist for the same base name. If a static image is
    # present and a placeholder GIF exists, remove the GIF so the project
    # uses the user's image going forward.
    base, _ = os.path.splitext(path)
    # priority order: png/jpg/jpeg, then gif
    for ext in ('.png', '.jpg', '.jpeg', '.gif'):
        cand = base + ext
        if os.path.exists(cand):
            # If we found a non-gif and a gif placeholder exists, remove the gif
            if ext in ('.png', '.jpg', '.jpeg'):
                gif_path = base + '.gif'
                try:
                    if os.path.exists(gif_path):
                        os.remove(gif_path)
                        print(f"Removed placeholder GIF: {gif_path}")
                except Exception:
                    pass
            return cand
    return path


def download_file(url, dest_path):
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    print(f'Downloading MediaPipe gesture model from {url}...')
    urllib.request.urlretrieve(url, dest_path)


def ensure_gesture_recognizer_model():
    model_path = os.path.join(MODEL_DIR, GESTURE_RECOGNIZER_FILENAME)
    if os.path.exists(model_path):
        return model_path
    download_file(GESTURE_RECOGNIZER_URL, model_path)
    return model_path


def load_gesture_recognizer(model_path):
    from mediapipe.tasks.python.vision import gesture_recognizer
    from mediapipe.tasks.python.core.base_options import BaseOptions

    base_options = BaseOptions(model_asset_path=model_path)
    options = gesture_recognizer.GestureRecognizerOptions(
        base_options=base_options
    )
    return gesture_recognizer.GestureRecognizer.create_from_options(options)


def recognize_gesture_with_task(frame, recognizer):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = recognizer.recognize(mp_image)
    if not result.gestures:
        return None

    top_hand_gestures = result.gestures[0]
    if not top_hand_gestures:
        return None

    label = top_hand_gestures[0].category_name or top_hand_gestures[0].display_name
    if label == 'Thumb_Up':
        return 'thumbs_up'
    if label == 'Victory':
        return 'peace_cat'
    if label == 'Closed_Fist':
        return 'fist'
    return None


def fingers_up(landmarks):
    """
    Check which fingers are up based on hand landmarks from MediaPipe.
    landmarks is a list of NormalizedLandmark objects.
    Returns dict with 'thumb', 'index', 'middle', 'ring', 'pinky' status.
    """
    # Tip indices for each finger
    tip_ids = {
        'thumb': 4,
        'index': 8,
        'middle': 12,
        'ring': 16,
        'pinky': 20
    }
    
    # PIP (Proximal InterPhalangeal) indices for comparison
    pip_ids = {
        'index': 6,
        'middle': 10,
        'ring': 14,
        'pinky': 18
    }
    
    # MCP index for thumb
    thumb_mcp = 2
    
    fingers_status = {}
    
    # Check index, middle, ring, pinky (if tip.y < pip.y, finger is up)
    for name in ['index', 'middle', 'ring', 'pinky']:
        tip_y = landmarks[tip_ids[name]].y
        pip_y = landmarks[pip_ids[name]].y
        fingers_status[name] = tip_y < pip_y - 0.02  # threshold
    
    # Check thumb (if tip.x < mcp.x, thumb is up/out)
    thumb_tip_x = landmarks[tip_ids['thumb']].x
    thumb_mcp_x = landmarks[thumb_mcp].x
    fingers_status['thumb'] = thumb_tip_x < thumb_mcp_x - 0.02
    
    return fingers_status


def detect_gesture(landmarks):
    """
    Detect gesture from hand landmarks.
    Returns: 'thumbs_up', 'peace_cat', 'fist', 'shaka_cat', or None
    """
    fingers = fingers_up(landmarks)
    
    # Fist: all fingers folded
    if not any(fingers.values()):
        return 'fist'
    
    # Thumbs up: only thumb is up, all others down
    if fingers['thumb'] and not (fingers['index'] or fingers['middle'] or fingers['ring'] or fingers['pinky']):
        return 'thumbs_up'
    
    # Peace sign: index and middle up, ring and pinky down (thumb can be either)
    if fingers['index'] and fingers['middle'] and not (fingers['ring'] or fingers['pinky']):
        return 'peace_cat'

    # Shaka/call-me pose: thumb and pinky out, middle fingers folded.
    if fingers['thumb'] and fingers['pinky'] and not (fingers['index'] or fingers['middle'] or fingers['ring']):
        return 'shaka_cat'

    return None


def hand_center(landmarks):
    """Return a stable hand center from palm landmarks in normalized coordinates."""
    palm_ids = [0, 1, 5, 9, 13, 17]
    x = sum(landmarks[idx].x for idx in palm_ids) / len(palm_ids)
    y = sum(landmarks[idx].y for idx in palm_ids) / len(palm_ids)
    return x, y


def hand_nose_distance(hand_landmarks, nose_point):
    """Return the closest hand landmark distance to the nose."""
    nose_x, nose_y = nose_point
    distances = [
        ((landmark.x - nose_x) ** 2 + (landmark.y - nose_y) ** 2) ** 0.5
        for landmark in hand_landmarks
    ]
    return min(distances)


def get_nose_point(face_landmarks):
    """Return nose tip coordinates from MediaPipe FaceMesh landmarks."""
    nose_tip = face_landmarks.landmark[1]
    return nose_tip.x, nose_tip.y


def face_width(face_landmarks):
    """Return approximate face width from cheek landmarks."""
    landmarks = face_landmarks.landmark
    return max(landmark_distance(landmarks[234], landmarks[454]), 0.001)


def detect_sideeye_head_turn(face_landmarks):
    """Detect head turned left or right from nose offset between cheeks."""
    landmarks = face_landmarks.landmark
    left_cheek = landmarks[234]
    right_cheek = landmarks[454]
    nose = landmarks[1]
    width = face_width(face_landmarks)
    face_center_x = (left_cheek.x + right_cheek.x) / 2
    nose_offset = (nose.x - face_center_x) / width
    return abs(nose_offset) > 0.11


def detect_head_up(face_landmarks):
    """Detect head lifted upward by comparing nose height to the face box."""
    landmarks = face_landmarks.landmark
    top = landmarks[10]
    chin = landmarks[152]
    nose = landmarks[1]
    face_height = max(abs(chin.y - top.y), 0.001)
    nose_position = (nose.y - top.y) / face_height
    return nose_position < 0.40


def detect_smile(frame, face_landmarks):
    """Detect a closed-mouth smile or a teeth-showing smile."""
    landmarks = face_landmarks.landmark
    height, width_px = frame.shape[:2]
    width = face_width(face_landmarks)
    mouth_width = landmark_distance(landmarks[61], landmarks[291])
    mouth_open = landmark_distance(landmarks[13], landmarks[14])
    mouth_width_ratio = mouth_width / width
    mouth_open_ratio = mouth_open / width

    closed_smile = mouth_width_ratio > 0.42 and mouth_open_ratio < 0.18

    mouth_ids = [13, 14, 78, 308, 61, 291, 17, 0]
    xs = [landmarks[idx].x for idx in mouth_ids]
    ys = [landmarks[idx].y for idx in mouth_ids]
    x1 = max(int((min(xs) - 0.02) * width_px), 0)
    x2 = min(int((max(xs) + 0.02) * width_px), width_px)
    y1 = max(int((min(ys) - 0.02) * height), 0)
    y2 = min(int((max(ys) + 0.03) * height), height)

    teeth_smile = False
    if x2 > x1 and y2 > y1:
        roi = frame[y1:y2, x1:x2]
        if roi.size:
            b, g, r = cv2.split(roi)
            white_pixels = (r > 145) & (g > 145) & (b > 145) & (np.abs(r - g) < 45) & (np.abs(r - b) < 55)
            white_ratio = float(np.count_nonzero(white_pixels)) / white_pixels.size
            teeth_smile = mouth_width_ratio > 0.38 and mouth_open_ratio > 0.035 and white_ratio > 0.025

    return closed_smile or teeth_smile


def detect_tongue_out(frame, face_landmarks):
    """Approximate tongue-out by looking for an open mouth with pink/red pixels."""
    landmarks = face_landmarks.landmark
    height, width = frame.shape[:2]
    face_w = face_width(face_landmarks)

    mouth_open_ratio = landmark_distance(landmarks[13], landmarks[14]) / face_w
    if mouth_open_ratio < 0.075:
        return False

    mouth_ids = [13, 14, 78, 308, 61, 291, 17, 0]
    xs = [landmarks[idx].x for idx in mouth_ids]
    ys = [landmarks[idx].y for idx in mouth_ids]
    x1 = max(int((min(xs) - 0.03) * width), 0)
    x2 = min(int((max(xs) + 0.03) * width), width)
    y1 = max(int((min(ys) - 0.01) * height), 0)
    y2 = min(int((max(ys) + 0.05) * height), height)

    if x2 <= x1 or y2 <= y1:
        return False

    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return False

    b, g, r = cv2.split(roi)
    red_pixels = (r > 90) & (r > g * 1.12) & (r > b * 1.05)
    red_ratio = float(np.count_nonzero(red_pixels)) / red_pixels.size
    return red_ratio > 0.035 or mouth_open_ratio > 0.16


def detect_scuba_cat_motion(hand_landmarks, nose_point, motion_state):
    """
    Trigger scuba cat when the hand covers the nose area and moves enough to
    resemble the scuba-cat nose-covering motion.
    """
    if nose_point is None:
        motion_state['positions'].clear()
        return False

    now = time.time()
    center_x, center_y = hand_center(hand_landmarks)
    nose_x, nose_y = nose_point

    close_to_nose = hand_nose_distance(hand_landmarks, nose_point)
    near_nose = close_to_nose < 0.18

    if not near_nose:
        motion_state['positions'].clear()
        return False

    positions = motion_state['positions']
    positions.append((now, center_x, center_y))

    recent = [point for point in positions if now - point[0] <= 1.0]
    positions.clear()
    positions.extend(recent)

    if len(recent) < 4:
        return False

    xs = [point[1] for point in recent]
    ys = [point[2] for point in recent]
    x_span = max(xs) - min(xs)
    y_span = max(ys) - min(ys)

    return x_span > 0.035 or y_span > 0.035


def landmark_distance(a, b):
    """Return normalized distance between two MediaPipe landmarks."""
    return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5


def detect_heart_cat_pose(all_hand_landmarks):
    """Detect a two-hand heart pose from hand landmarks."""
    if all_hand_landmarks is None or len(all_hand_landmarks) < 2:
        return False

    first = all_hand_landmarks[0].landmark
    second = all_hand_landmarks[1].landmark

    first_index_tip = first[8]
    second_index_tip = second[8]
    first_thumb_tip = first[4]
    second_thumb_tip = second[4]

    index_tips_close = landmark_distance(first_index_tip, second_index_tip) < 0.13
    thumb_tips_close = landmark_distance(first_thumb_tip, second_thumb_tip) < 0.16
    thumbs_below_indexes = (
        first_thumb_tip.y > first_index_tip.y
        and second_thumb_tip.y > second_index_tip.y
    )

    return index_tips_close and thumb_tips_close and thumbs_below_indexes


def detect_cat_respect_pose(hand_landmarks, face_landmarks):
    """Detect a hand touching or hovering close to the eyebrow area."""
    if hand_landmarks is None or face_landmarks is None:
        return False

    landmarks = face_landmarks.landmark
    width = face_width(face_landmarks)

    eyebrow_points = [
        landmarks[65],
        landmarks[105],
        landmarks[107],
        landmarks[295],
        landmarks[334],
        landmarks[336],
    ]
    finger_tip_ids = [4, 8, 12, 16, 20]

    closest = min(
        landmark_distance(hand_landmarks[finger_id], eyebrow)
        for finger_id in finger_tip_ids
        for eyebrow in eyebrow_points
    )

    return closest < 0.12 * width


def main():
    gifs_dir = os.path.join(os.path.dirname(__file__), 'gifs')
    ensure_gifs(gifs_dir)

    model_path = None
    gesture_recognizer = None
    hand_detector = None
    face_mesh = None
    pose_detector = None

    try:
        model_path = ensure_gesture_recognizer_model()
        gesture_recognizer = load_gesture_recognizer(model_path)
        print(f'Loaded MediaPipe gesture recognizer model from {model_path}')
    except Exception as exc:
        print('Warning: Could not initialize MediaPipe GestureRecognizer:', exc)
        try:
            mp_hands = mp.solutions.hands
            hand_detector = mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                min_detection_confidence=0.5,
            )
            print('Falling back to MediaPipe Hands solution API')
        except Exception as exc2:
            print('Warning: Could not initialize MediaPipe Hands fallback:', exc2)

    try:
        mp_hands = mp.solutions.hands
        if hand_detector is None:
            hand_detector = mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )

        mp_face_mesh = mp.solutions.face_mesh
        face_mesh = mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        mp_pose = mp.solutions.pose
        pose_detector = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        print('Loaded hand, face, and pose tracking for scuba cat motion')
    except Exception as exc:
        print('Warning: Could not initialize scuba cat motion tracking:', exc)

        # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('ERROR: Could not open webcam.')
        return

    window_name = 'AI Animal Meme Reaction Booth'
    button_state = {
        'next_rect': None,
        'next_requested': False,
        'qr_rect': None,
        'qr_requested': False,
        'redo_rect': None,
        'redo_requested': False,
    }

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONUP:
            return
        if is_point_in_rect(x, y, button_state.get('next_rect')):
            button_state['next_requested'] = True
        elif is_point_in_rect(x, y, button_state.get('qr_rect')):
            button_state['qr_requested'] = True
        elif is_point_in_rect(x, y, button_state.get('redo_rect')):
            button_state['redo_requested'] = True

    cv2.namedWindow(window_name)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.setMouseCallback(window_name, on_mouse)
    screen_w, screen_h = get_screen_size()

    target_h = 480

    # Load default GIF frames (will reload per gesture as needed)
    gif_cache = {}
    gif_delay_cache = {}
    gif_indices = defaultdict(int)
    gif_timestamps = defaultdict(lambda: time.time())

    gesture_to_file = {
        'thumbs_up': os.path.join(gifs_dir, 'thumbs_up.gif'),
        'peace_cat': os.path.join(gifs_dir, 'peace_cat.gif'),
        'fist': os.path.join(gifs_dir, 'fist.gif'),
        'scuba_cat': os.path.join(gifs_dir, 'scuba_cat.gif'),
        'shaka_cat': os.path.join(gifs_dir, 'shaka_cat.gif'),
        'sideeye_dog': os.path.join(gifs_dir, 'sideeye_dog.gif'),
        'tongue_dog': os.path.join(gifs_dir, 'tongue_dog.gif'),
        'happy_cat': os.path.join(gifs_dir, 'happy_cat.gif'),
        'heart_cat': os.path.join(gifs_dir, 'heart_cat.gif'),
        'cat_respect': os.path.join(gifs_dir, 'cat_respect.gif'),
        'default': os.path.join(gifs_dir, 'default.gif')
    }

    gesture_labels = {
        'thumbs_up': ('Gesture detected: Thumbs Up', 'Meme reaction: Happy Dog'),
        'peace_cat': ('Gesture detected: Peace Sign', 'Meme reaction: Peace Cat'),
        'fist': ('Gesture detected: Fist', 'Meme reaction: Brave Dog'),
        'scuba_cat': ('Gesture detected: Nose Cover Motion', 'Meme reaction: Scuba Cat'),
        'shaka_cat': ('Gesture detected: Shaka Pose', 'Meme reaction: Shaka Cat'),
        'sideeye_dog': ('Gesture detected: Head Turn', 'Meme reaction: Sideeye Dog'),
        'tongue_dog': ('Gesture detected: Tongue Out', 'Meme reaction: Tongue Dog'),
        'happy_cat': ('Gesture detected: Smile', 'Meme reaction: Happy Cat'),
        'heart_cat': ('Gesture detected: Heart Pose', 'Meme reaction: Heart Cat'),
        'cat_respect': ('Gesture detected: Salute Pose', 'Meme reaction: Cat Respect'),
        'default': ('Gesture detected: None', 'Meme reaction: Default')
    }

    last_gesture = None
    scuba_cat_until = 0
    scuba_motion_state = {'positions': deque(maxlen=16)}
    stable_candidate = None
    stable_candidate_since = 0
    stable_gestures = {'sideeye_dog', 'tongue_dog', 'happy_cat', 'cat_respect'}
    stable_required_seconds = 0.45
    capture_candidate = None
    capture_candidate_since = 0
    last_capture_time = 0
    last_captured_gesture = None
    upload_state = {
        'status': 'Cloud QR ready',
        'url': '',
        'qr': None,
        'path': '',
        'is_uploading': False,
        'error': '',
    }
    qr_locked = False
    preview_locked = False
    preview_frame = None
    preview_path = ''
    preview_gesture = ''

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Mirror image so it feels natural
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        gesture = None
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        nose_point = None
        hand_landmarks = None
        hand_results = None
        face_results = None
        pose_results = None
        if face_mesh is not None:
            face_results = face_mesh.process(rgb)
            if face_results.multi_face_landmarks:
                nose_point = get_nose_point(face_results.multi_face_landmarks[0])

        if hand_detector is not None:
            hand_results = hand_detector.process(rgb)
            if hand_results.multi_hand_landmarks:
                hand_landmarks = hand_results.multi_hand_landmarks[0].landmark

        if pose_detector is not None:
            pose_results = pose_detector.process(rgb)

        # Resize webcam display to target height.
        scale = target_h / h
        webcam_display = cv2.resize(frame, (int(w * scale), target_h))

        now = time.time()
        if upload_state.get('qr') is not None:
            qr_locked = True
        detection_locked = qr_locked or preview_locked or upload_state.get('is_uploading', False)

        if not detection_locked and hand_landmarks is not None and detect_scuba_cat_motion(hand_landmarks, nose_point, scuba_motion_state):
            scuba_cat_until = now + 1.25

        if not detection_locked and now < scuba_cat_until:
            gesture = 'scuba_cat'

        if not detection_locked and gesture is None and hand_results is not None and detect_heart_cat_pose(hand_results.multi_hand_landmarks):
            gesture = 'heart_cat'

        if (
            not detection_locked
            and gesture is None
            and hand_landmarks is not None
            and face_results is not None
            and face_results.multi_face_landmarks
            and detect_cat_respect_pose(hand_landmarks, face_results.multi_face_landmarks[0])
        ):
            gesture = 'cat_respect'

        if not detection_locked and gesture is None and face_results is not None and face_results.multi_face_landmarks:
            face_landmarks = face_results.multi_face_landmarks[0]
            if detect_tongue_out(frame, face_landmarks):
                gesture = 'tongue_dog'
            elif detect_sideeye_head_turn(face_landmarks):
                gesture = 'sideeye_dog'
            elif detect_smile(frame, face_landmarks):
                gesture = 'happy_cat'

        if not detection_locked and gesture_recognizer is not None:
            try:
                recognized_gesture = recognize_gesture_with_task(frame, gesture_recognizer)
                if gesture is None and recognized_gesture:
                    gesture = recognized_gesture
            except Exception as exc:
                print('Warning: gesture recognizer failed:', exc)

        if not detection_locked and gesture is None and hand_landmarks is not None:
            gesture = detect_gesture(hand_landmarks)

        if detection_locked:
            gesture = last_gesture or 'default'

        if gesture in stable_gestures:
            if stable_candidate != gesture:
                stable_candidate = gesture
                stable_candidate_since = now
                gesture = None
            elif now - stable_candidate_since < stable_required_seconds:
                gesture = None
        elif gesture is not None:
            stable_candidate = None
            stable_candidate_since = 0

        if gesture:
            last_gesture = gesture

        if gesture is None:
            gesture = 'default'

        # Load media frames for the gesture if not cached (supports GIF/PNG/JPG)
        if gesture not in gif_cache:
            media_path = find_media_variant(gesture_to_file.get(gesture, gesture_to_file['default']))
            frames, delays = load_gif_frames_with_delays(media_path, target_h)
            delays = speed_up_delays(delays, GLOBAL_GIF_SPEED_MULTIPLIER)
            if gesture == 'peace_cat':
                delays = speed_up_delays(delays, 0.45)
            if gesture == 'heart_cat':
                delays = speed_up_delays(delays, 0.45)
            gif_cache[gesture] = frames
            gif_delay_cache[gesture] = delays
            gif_indices[gesture] = 0

        frames = gif_cache[gesture]
        frame_delays = gif_delay_cache[gesture]

        # Advance animated media using the GIF's own frame timing.
        now = time.time()
        frame_delay = frame_delays[gif_indices[gesture] % len(frame_delays)]
        if now - gif_timestamps[gesture] > frame_delay:
            gif_indices[gesture] = (gif_indices[gesture] + 1) % len(frames)
            gif_timestamps[gesture] = now

        gif_frame = frames[gif_indices[gesture]]

        # Combine webcam_display (left) and gif_frame (right)
        left = webcam_display
        right = gif_frame
        
        # Ensure same height
        if left.shape[0] != right.shape[0]:
            right = cv2.resize(right, (int(right.shape[1] * (left.shape[0] / right.shape[0])), left.shape[0]))

        # Create canvas with left (webcam) and right (gif)
        canvas = np.zeros((left.shape[0], left.shape[1] + right.shape[1], 3), dtype=np.uint8)
        canvas[:, :left.shape[1]] = left
        canvas[:, left.shape[1]:] = right

        # Overlay text on the right panel
        label1, label2 = gesture_labels.get(gesture, gesture_labels['default'])
        x0 = left.shape[1] + 10
        cv2.putText(canvas, label1, (x0, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, label2, (x0, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)

        # Show quit instruction
        cv2.putText(canvas, "Press Q to quit", (10, canvas.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        countdown_number = 0
        if qr_locked or preview_locked:
            pass
        elif gesture == 'default':
            capture_candidate = None
            capture_candidate_since = 0
            last_captured_gesture = None
        else:
            if capture_candidate != gesture:
                capture_candidate = gesture
                capture_candidate_since = now

            held_long_enough = now - capture_candidate_since >= AUTO_CAPTURE_DELAY
            cooled_down = now - last_capture_time >= CAPTURE_COOLDOWN
            new_pose = last_captured_gesture != gesture
            can_upload = not upload_state.get('is_uploading', False)
            capture_frame_ready = is_capture_frame_ready(
                gesture,
                gif_indices[gesture],
                len(frames),
            )

            remaining = AUTO_CAPTURE_DELAY - (now - capture_candidate_since)
            if cooled_down and new_pose and can_upload and remaining > 0:
                countdown_number = min(3, max(1, int(np.ceil(remaining / (AUTO_CAPTURE_DELAY / 3)))))

            if held_long_enough and cooled_down and new_pose and can_upload and capture_frame_ready:
                capture_canvas = canvas.copy()
                image_path = save_capture_image(capture_canvas, gesture)
                last_capture_time = now
                last_captured_gesture = gesture
                preview_frame = capture_canvas
                preview_path = image_path
                preview_gesture = gesture
                preview_locked = True
                qr_locked = False

        if countdown_number:
            draw_countdown(canvas, countdown_number)

        qr_status = upload_state.get('status', '')
        if not cloudinary_is_configured():
            qr_status = 'Set Cloudinary env'
        if qrcode is None:
            qr_status = 'Install qrcode package'
        if cloudinary is None:
            qr_status = 'Install cloudinary pkg'

        if preview_locked:
            draw_preview_panel(canvas, preview_frame, button_state)
            button_state['next_rect'] = None
        elif upload_state.get('qr') is not None or upload_state.get('is_uploading') or upload_state.get('error') or qr_status.startswith('Set '):
            draw_qr_panel(
                canvas,
                upload_state.get('qr'),
                qr_status,
                upload_state.get('url') or upload_state.get('error', ''),
                button_state,
            )
            button_state['qr_rect'] = None
            button_state['redo_rect'] = None
            cv2.putText(
                canvas,
                "Tap NEXT VISITOR to continue",
                (max(canvas.shape[1] - 300, 10), max(canvas.shape[0] - 390, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (30, 30, 30),
                2,
                cv2.LINE_AA,
            )
        else:
            button_state['next_rect'] = None
            button_state['qr_rect'] = None
            button_state['redo_rect'] = None

        display_canvas, display_scale, display_x, display_y = fit_frame_to_screen(
            canvas,
            screen_w,
            screen_h,
        )
        button_state['next_rect'] = transform_rect(
            button_state.get('next_rect'),
            display_scale,
            display_x,
            display_y,
        )
        button_state['qr_rect'] = transform_rect(
            button_state.get('qr_rect'),
            display_scale,
            display_x,
            display_y,
        )
        button_state['redo_rect'] = transform_rect(
            button_state.get('redo_rect'),
            display_scale,
            display_x,
            display_y,
        )

        # Display the combined frame
        cv2.imshow(window_name, display_canvas)

        # Wait for key press
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == ord('Q'):
            break
        if (key == ord('u') or key == ord('U') or button_state.get('qr_requested')) and preview_locked:
            button_state['qr_requested'] = False
            button_state['redo_requested'] = False
            preview_locked = False
            qr_locked = True
            start_cloudinary_upload(preview_path, preview_gesture, upload_state)
        if (key == ord('x') or key == ord('X') or button_state.get('redo_requested')) and preview_locked:
            button_state['qr_requested'] = False
            button_state['redo_requested'] = False
            preview_locked = False
            preview_frame = None
            preview_path = ''
            preview_gesture = ''
            capture_candidate = None
            capture_candidate_since = 0
            last_captured_gesture = None
            stable_candidate = None
            stable_candidate_since = 0
            button_state['qr_rect'] = None
            button_state['redo_rect'] = None
        if key == ord('r') or key == ord('R') or button_state.get('next_requested'):
            button_state['next_requested'] = False
            button_state['qr_requested'] = False
            button_state['redo_requested'] = False
            qr_locked = False
            preview_locked = False
            preview_frame = None
            preview_path = ''
            preview_gesture = ''
            capture_candidate = None
            capture_candidate_since = 0
            last_captured_gesture = None
            stable_candidate = None
            stable_candidate_since = 0
            button_state['qr_rect'] = None
            button_state['redo_rect'] = None
            upload_state.update({
                'status': 'Cloud QR ready',
                'url': '',
                'qr': None,
                'path': '',
                'is_uploading': False,
                'error': '',
            })

    # Clean up
    if gesture_recognizer is not None:
        gesture_recognizer.close()
    if hand_detector is not None:
        hand_detector.close()
    if face_mesh is not None:
        face_mesh.close()
    if pose_detector is not None:
        pose_detector.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
