
import hashlib
import io
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import av
import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer
from ultralytics import YOLO

try:
    import open_clip
except Exception:
    open_clip = None


APP_NAME = "Smart City Surveillance System"
CUSTOM_MODEL_PATH = "runs/train/smart_city_custom/weights/best.pt"
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


st.set_page_config(
    page_title=APP_NAME,
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


DEFAULT_STATE = {
    "loaded_yolo_model": None,
    "loaded_clip_bundle": None,
    "loaded_model_signature": None,
    "engine_ready": False,
    "reference_profile": None,
    "reference_signature": None,
    "processed_video_path": None,
    "raw_video_path": None,
    "processed_csv_path": None,
    "last_image_result": None,
    "last_image_table": None,
    "last_video_table": None,
    "last_metrics": None,
    "process_log": [],
}

for k, v in DEFAULT_STATE.items():
    if k not in st.session_state:
        st.session_state[k] = v


def add_log(message: str):
    now = time.strftime("%H:%M:%S")
    st.session_state.process_log.append(f"[{now}] {message}")
    st.session_state.process_log = st.session_state.process_log[-16:]


# =========================
# UI STYLE
# =========================
st.markdown(
    """
    <style>
    .stApp { background: #000000; color: #dbeafe; }
    header[data-testid="stHeader"] { background: rgba(0,0,0,0); height: 0rem; }
    .main .block-container {
        padding-top: 0.7rem; padding-left: 0.8rem; padding-right: 0.8rem;
        padding-bottom: 0.8rem; max-width: 100%;
    }
    .app-title {
        color: #00eaff; font-size: 1.45rem; font-weight: 950; letter-spacing: 0.20em;
        line-height: 1.1; text-transform: uppercase; text-shadow: 0 0 18px rgba(0,234,255,0.65);
        margin-bottom: 0.2rem;
    }
    .app-subtitle { color: #94a3b8; font-size: 0.80rem; letter-spacing: 0.08em; margin-bottom: 1rem; }
    .section-title {
        color: #a5f3fc; font-weight: 900; letter-spacing: 0.16em; text-transform: uppercase;
        font-size: 0.80rem; margin-top: 0.4rem; margin-bottom: 0.45rem;
    }
    .glass-card, .control-panel {
        background: linear-gradient(180deg, rgba(7,15,26,0.95), rgba(2,6,23,0.95));
        border: 1px solid rgba(0, 234, 255, 0.24); border-radius: 14px; padding: 12px 14px;
        box-shadow: 0 0 32px rgba(0,234,255,0.08);
    }
    .data-row { display: flex; justify-content: space-between; border-bottom: 1px solid rgba(148,163,184,0.15); padding: 0.34rem 0; gap: 0.5rem; }
    .data-label { color: #38bdf8; font-size: 0.68rem; font-weight: 800; letter-spacing: 0.08em; text-transform: uppercase; }
    .data-value { color: #f8fafc; font-size: 0.72rem; font-weight: 700; text-align: right; word-break: break-word; }
    .status-pill {
        display: inline-block; padding: 0.55rem 0.85rem; border-radius: 12px;
        background: rgba(15, 23, 42, 0.95); border: 1px solid rgba(0, 234, 255, 0.28);
        color: #67e8f9; font-weight: 950; font-size: 0.78rem; letter-spacing: 0.04em;
        margin-left: 0.4rem; text-align: center; min-width: 76px;
    }
    .source-line { color: #00eaff; font-weight: 800; font-size: 0.84rem; margin-bottom: 0.7rem; text-align: right; }
    .video-frame {
        border: 1px solid rgba(0, 234, 255, 0.36); border-radius: 8px; background: #020617;
        padding: 0.45rem; box-shadow: 0 0 40px rgba(0,234,255,0.12);
    }
    .stTabs [data-baseweb="tab-list"] { gap: 0.25rem; background: rgba(15,23,42,0.88); border-radius: 10px; padding: 0.25rem; }
    .stTabs [data-baseweb="tab"] { border-radius: 8px; color: #cbd5e1; font-size: 0.76rem; font-weight: 800; padding-left: 0.6rem; padding-right: 0.6rem; }
    .stButton > button, .stDownloadButton > button {
        width: 100%; background: linear-gradient(90deg, rgba(8,145,178,0.25), rgba(14,165,233,0.18));
        color: #a5f3fc; border: 1px solid rgba(0,234,255,0.55); border-radius: 9px;
        font-weight: 900; letter-spacing: 0.04em; min-height: 2.35rem;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        color: #ffffff; border-color: #67e8f9; box-shadow: 0 0 28px rgba(0,234,255,0.24);
    }
    [data-testid="stFileUploader"] section {
        background: rgba(15, 23, 42, 0.80); border: 1px solid rgba(0,234,255,0.25); border-radius: 10px;
    }
    .process-log {
        height: 116px; overflow-y: auto; background: rgba(2,6,23,0.96);
        border: 1px solid rgba(0,234,255,0.22); border-radius: 10px; padding: 10px 12px;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        color: #22d3ee; font-size: 0.72rem; line-height: 1.45;
    }
    .warn-box {
        background: rgba(120,53,15,0.35); border: 1px solid rgba(251,191,36,0.35);
        color: #fde68a; padding: 0.8rem; border-radius: 10px; font-size: 0.86rem;
    }
    .success-box {
        background: rgba(20,83,45,0.35); border: 1px solid rgba(34,197,94,0.35);
        color: #bbf7d0; padding: 0.8rem; border-radius: 10px; font-size: 0.86rem;
    }
    .footer { color: #334155; text-align: center; font-size: 0.75rem; margin-top: 0.5rem; }
    iframe { border-radius: 10px !important; border: 1px solid rgba(0,234,255,0.25) !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================
# CONSTANTS
# =========================
CUSTOM_CLASSES = [
    "Any",
    "phone",
    "student_id_card",
    "bag",
    "helmet",
    "knife",
    "weapon",
    "suspicious_object",
]
COMMON_CLASSES = [
    "person", "car", "truck", "bus", "motorcycle", "bicycle",
    "cell phone", "backpack", "bottle", "chair", "laptop", "book",
    "cup", "handbag", "umbrella", "dog", "cat"
]
ALL_CLASSES = CUSTOM_CLASSES + [c for c in COMMON_CLASSES if c not in CUSTOM_CLASSES]

CLIP_MODEL_OPTIONS = {
    "Balanced: OpenCLIP ViT-B-32": ("ViT-B-32", "laion2b_s34b_b79k"),
    "Better but slower: OpenCLIP ViT-B-16": ("ViT-B-16", "laion2b_s34b_b88k"),
}
TRACKERS = {
    "BoT-SORT Stable": "botsort.yaml",
    "ByteTrack Fast": "bytetrack.yaml",
}
COLOR_NAMES = [
    ("black", (0, 0, 0)), ("white", (255, 255, 255)), ("gray", (128, 128, 128)),
    ("red", (210, 45, 45)), ("maroon", (128, 0, 32)), ("orange", (245, 130, 32)),
    ("yellow", (240, 220, 50)), ("green", (40, 160, 80)), ("blue", (50, 110, 220)),
    ("cyan", (50, 200, 220)), ("purple", (120, 70, 180)), ("pink", (230, 90, 150)),
    ("brown", (130, 80, 40)),
]
COLOR_WORDS = {name for name, _ in COLOR_NAMES}


@dataclass
class ReferenceProfile:
    signature: str
    original_rgb: np.ndarray
    target_crop_rgb: np.ndarray
    torso_crop_rgb: Optional[np.ndarray]
    head_crop_rgb: Optional[np.ndarray]
    legs_crop_rgb: Optional[np.ndarray]
    full_embedding: Optional[torch.Tensor]
    torso_embedding: Optional[torch.Tensor]
    full_hist: Optional[np.ndarray]
    torso_hist: Optional[np.ndarray]
    legs_hist: Optional[np.ndarray]
    dominant_color: str
    pants_color: str
    reference_color_profile: dict
    detected_class: str
    notes: str


def available_models():
    models = []
    if Path(CUSTOM_MODEL_PATH).exists():
        models.append(CUSTOM_MODEL_PATH)
    models += ["yolo11s.pt", "yolo11n.pt", "yolo11m.pt", "yolov8s.pt", "yolov8n.pt"]
    return models


# =========================
# MODEL LOADING
# =========================
@st.cache_resource
def load_yolo(model_name: str):
    return YOLO(model_name)


@st.cache_resource
def load_clip_model(model_name: str, pretrained_name: str):
    if open_clip is None:
        return None, None, None, None

    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained_name)
    tokenizer = open_clip.get_tokenizer(model_name)
    model = model.to(device)
    model.eval()
    return model, preprocess, tokenizer, device


# =========================
# FEATURE FUNCTIONS
# =========================
def safe_crop(frame_rgb, box, padding=0):
    h, w = frame_rgb.shape[:2]
    x1, y1, x2, y2 = box
    x1 = max(0, int(x1) - padding)
    y1 = max(0, int(y1) - padding)
    x2 = min(w - 1, int(x2) + padding)
    y2 = min(h - 1, int(y2) + padding)
    if x2 <= x1 or y2 <= y1:
        return None
    crop = frame_rgb[y1:y2, x1:x2]
    if crop.size == 0 or crop.shape[0] < 18 or crop.shape[1] < 18:
        return None
    return crop


def relative_crop(img_rgb, x1r, y1r, x2r, y2r):
    if img_rgb is None:
        return None
    h, w = img_rgb.shape[:2]
    x1, y1, x2, y2 = int(w * x1r), int(h * y1r), int(w * x2r), int(h * y2r)
    crop = img_rgb[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    return crop if crop.size else None


def person_torso_crop(person_rgb):
    crop = relative_crop(person_rgb, 0.22, 0.25, 0.78, 0.62)
    if crop is not None:
        return crop
    return person_rgb


def person_head_crop(person_rgb):
    crop = relative_crop(person_rgb, 0.22, 0.02, 0.78, 0.25)
    return crop


def person_legs_crop(person_rgb):
    crop = relative_crop(person_rgb, 0.18, 0.58, 0.82, 0.96)
    return crop


def image_embedding(image_rgb, clip_model, preprocess, device):
    if clip_model is None or image_rgb is None:
        return None
    try:
        image = Image.fromarray(image_rgb)
        tensor = preprocess(image).unsqueeze(0).to(device)
        with torch.no_grad():
            features = clip_model.encode_image(tensor)
            features /= features.norm(dim=-1, keepdim=True)
        return features
    except Exception:
        return None


def text_embedding(prompt, clip_model, tokenizer, device):
    if clip_model is None or not prompt.strip():
        return None
    try:
        text_tensor = tokenizer([prompt]).to(device)
        with torch.no_grad():
            features = clip_model.encode_text(text_tensor)
            features /= features.norm(dim=-1, keepdim=True)
        return features
    except Exception:
        return None


def cosine_score(a, b):
    if a is None or b is None:
        return 0.0
    try:
        return float((a @ b.T).item())
    except Exception:
        return 0.0


def normalize_clip_score(value):
    return float(np.clip((value - 0.08) / 0.22, 0.0, 1.0))


def color_histogram(image_rgb):
    if image_rgb is None:
        return None
    try:
        resized = cv2.resize(image_rgb, (128, 128))
        hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [36, 24, 12], [0, 180, 0, 256, 0, 256])
        cv2.normalize(hist, hist)
        return hist
    except Exception:
        return None


def histogram_similarity(hist_a, hist_b):
    if hist_a is None or hist_b is None:
        return 0.0
    try:
        raw = cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL)
        return float(max(0.0, min(1.0, (raw + 1.0) / 2.0)))
    except Exception:
        return 0.0


def clothing_color_profile(image_rgb):
    """
    Robust clothing color profile from a central body crop.
    This prevents "only one person exists, so select him anyway" behavior.
    """
    if image_rgb is None:
        return {"black": 0, "red": 0, "maroon": 0, "blue": 0, "yellow": 0, "green": 0, "white": 0, "gray": 0, "other": 1}

    try:
        img = cv2.resize(image_rgb, (96, 96))
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        h = hsv[:, :, 0].astype(np.float32)
        s = hsv[:, :, 1].astype(np.float32)
        v = hsv[:, :, 2].astype(np.float32)

        # Ignore bright low-saturation wall/background pixels.
        useful = ~((s < 35) & (v > 145))
        if useful.sum() < 100:
            useful = np.ones_like(v, dtype=bool)

        total = max(1, int(useful.sum()))

        black = ((v < 75) & useful)
        white = ((s < 40) & (v > 200) & useful)
        gray = ((s < 45) & (v >= 75) & (v <= 200) & useful)

        red_hue = ((h <= 12) | (h >= 165))
        red = (red_hue & (s > 45) & (v > 75) & useful)
        maroon = (red_hue & (s > 35) & (v > 35) & (v <= 120) & useful)

        orange = ((h > 12) & (h <= 25) & (s > 60) & (v > 70) & useful)
        yellow = ((h > 25) & (h <= 38) & (s > 55) & (v > 80) & useful)
        green = ((h > 38) & (h <= 85) & (s > 45) & (v > 55) & useful)
        blue = ((h > 85) & (h <= 130) & (s > 45) & (v > 45) & useful)
        purple = ((h > 130) & (h < 165) & (s > 45) & (v > 45) & useful)

        profile = {
            "black": float(black.sum() / total),
            "white": float(white.sum() / total),
            "gray": float(gray.sum() / total),
            "red": float(red.sum() / total),
            "maroon": float(maroon.sum() / total),
            "orange": float(orange.sum() / total),
            "yellow": float(yellow.sum() / total),
            "green": float(green.sum() / total),
            "blue": float(blue.sum() / total),
            "purple": float(purple.sum() / total),
        }
        used = sum(profile.values())
        profile["other"] = float(max(0.0, 1.0 - used))
        return profile
    except Exception:
        return {"black": 0, "red": 0, "maroon": 0, "blue": 0, "yellow": 0, "green": 0, "white": 0, "gray": 0, "other": 1}


def dominant_color_name(image_rgb):
    profile = clothing_color_profile(image_rgb)

    # Use strong color ratios before using RGB median.
    if profile["black"] >= 0.28 and (profile["red"] + profile["maroon"] + profile["blue"] + profile["yellow"] + profile["green"]) < 0.28:
        return "black"
    if profile["red"] + profile["maroon"] >= 0.18:
        return "maroon" if profile["maroon"] >= profile["red"] else "red"
    if profile["blue"] >= 0.16:
        return "blue"
    if profile["yellow"] >= 0.16:
        return "yellow"
    if profile["green"] >= 0.16:
        return "green"
    if profile["white"] >= 0.45:
        return "white"
    if profile["gray"] >= 0.35:
        return "gray"
    return max(profile, key=profile.get)


def color_match_score(ref_color, cand_color):
    if ref_color == "unknown" or cand_color == "unknown":
        return 0.35
    if ref_color == cand_color:
        return 1.0

    darks = {"black", "gray"}
    reds = {"red", "maroon", "pink", "brown"}
    blues = {"blue", "cyan"}
    if ref_color in darks and cand_color in darks:
        return 0.70
    if ref_color in reds and cand_color in reds:
        return 0.72
    if ref_color in blues and cand_color in blues:
        return 0.72

    return 0.0


def color_profile_similarity(ref_profile, cand_profile):
    keys = ["black", "red", "maroon", "blue", "yellow", "green", "white", "gray", "orange", "purple"]
    a = np.array([ref_profile.get(k, 0.0) for k in keys], dtype=np.float32)
    b = np.array([cand_profile.get(k, 0.0) for k in keys], dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-6:
        return 0.0
    return float(np.clip(np.dot(a, b) / denom, 0.0, 1.0))


def severe_color_mismatch(ref_profile, cand_profile, ref_color, cand_color):
    # Black reference should reject red/maroon/blue/yellow/green shirts even if only one person is visible.
    vivid_cand = (
        cand_profile.get("red", 0) + cand_profile.get("maroon", 0) +
        cand_profile.get("blue", 0) + cand_profile.get("yellow", 0) +
        cand_profile.get("green", 0) + cand_profile.get("orange", 0) +
        cand_profile.get("purple", 0)
    )

    if ref_color == "black":
        if (cand_color not in {"black", "gray"}) and vivid_cand >= 0.10:
            return True
        if cand_profile.get("red", 0) + cand_profile.get("maroon", 0) >= 0.08:
            return True
        return False

    if ref_color in {"red", "maroon"}:
        if cand_color in {"black", "blue", "yellow", "green", "white"}:
            return True

    if ref_color == "blue" and cand_color in {"black", "red", "maroon", "yellow", "green"}:
        return True

    if ref_color == "yellow" and cand_color in {"black", "red", "maroon", "blue", "green"}:
        return True

    return False


def prompt_color(prompt):
    words = prompt.lower().replace("-", " ").replace("_", " ").split()
    for w in words:
        if w in COLOR_WORDS:
            return w
    return None


def detect_reference_target(reference_rgb, yolo_model, class_filter):
    try:
        result = yolo_model.predict(reference_rgb, conf=0.10, imgsz=640, verbose=False)[0]
        names = result.names
        best = None
        if result.boxes is not None:
            for box in result.boxes:
                xyxy = box.xyxy[0].cpu().numpy()
                cls_id = int(box.cls[0].item())
                cls_name = names.get(cls_id, str(cls_id))
                conf = float(box.conf[0].item())
                if class_filter != "Any" and cls_name != class_filter:
                    continue
                area = max(0, xyxy[2] - xyxy[0]) * max(0, xyxy[3] - xyxy[1])
                score = area * conf
                if best is None or score > best["score"]:
                    best = {"box": xyxy, "class_name": cls_name, "score": score}
        if best:
            crop = safe_crop(reference_rgb, best["box"], padding=8)
            if crop is not None:
                return crop, best["class_name"], "Reference person/object was automatically cropped by detector."
    except Exception:
        pass
    return reference_rgb, class_filter if class_filter != "Any" else "reference", "Full reference image used because no clean target crop was detected."


def build_reference_profile(reference_bytes, class_filter, yolo_model, clip_bundle):
    signature = hashlib.md5(reference_bytes).hexdigest()
    pil = Image.open(io.BytesIO(reference_bytes)).convert("RGB")
    rgb = np.array(pil)
    clip_model, preprocess, tokenizer, device = clip_bundle

    target_crop, detected_class, notes = detect_reference_target(rgb, yolo_model, class_filter)
    torso_crop = person_torso_crop(target_crop) if detected_class == "person" or class_filter == "person" else None
    head_crop = person_head_crop(target_crop) if detected_class == "person" or class_filter == "person" else None
    legs_crop = person_legs_crop(target_crop) if detected_class == "person" or class_filter == "person" else None

    ref_color_profile = clothing_color_profile(torso_crop if torso_crop is not None else target_crop)
    dominant = dominant_color_name(torso_crop if torso_crop is not None else target_crop)
    pants = dominant_color_name(legs_crop) if legs_crop is not None else "unknown"

    return ReferenceProfile(
        signature=signature,
        original_rgb=rgb,
        target_crop_rgb=target_crop,
        torso_crop_rgb=torso_crop,
        head_crop_rgb=head_crop,
        legs_crop_rgb=legs_crop,
        full_embedding=image_embedding(target_crop, clip_model, preprocess, device),
        torso_embedding=image_embedding(torso_crop, clip_model, preprocess, device) if torso_crop is not None else None,
        full_hist=color_histogram(target_crop),
        torso_hist=color_histogram(torso_crop) if torso_crop is not None else None,
        legs_hist=color_histogram(legs_crop) if legs_crop is not None else None,
        dominant_color=dominant,
        pants_color=pants,
        reference_color_profile=ref_color_profile,
        detected_class=detected_class,
        notes=notes,
    )


def encode_text_query(prompt, clip_bundle):
    clip_model, preprocess, tokenizer, device = clip_bundle
    return text_embedding(f"a surveillance camera image of {prompt.strip()}", clip_model, tokenizer, device)


def compute_candidate_score(
    crop_rgb,
    class_name,
    prompt_embedding,
    reference_profile,
    clip_bundle,
    tracking_mode,
    clip_weight,
    color_weight,
    torso_weight,
    strict_reference,
    reject_color_mismatch,
    prompt_color_value,
):
    clip_model, preprocess, tokenizer, device = clip_bundle
    crop_emb = image_embedding(crop_rgb, clip_model, preprocess, device)
    text_score = normalize_clip_score(cosine_score(crop_emb, prompt_embedding))

    cand_torso = person_torso_crop(crop_rgb) if class_name == "person" else crop_rgb
    cand_legs = person_legs_crop(crop_rgb) if class_name == "person" else None
    cand_profile = clothing_color_profile(cand_torso)
    cand_color = dominant_color_name(cand_torso)
    cand_pants = dominant_color_name(cand_legs) if cand_legs is not None else "unknown"

    prompt_color_score = 0.5
    if prompt_color_value:
        prompt_color_score = color_match_score(prompt_color_value, cand_color)

    ref_score = 0.0
    shirt_hist_score = 0.0
    full_hist_score = 0.0
    full_clip_score = 0.0
    exact_color = 0.0
    profile_sim = 0.0
    mismatch = False

    if reference_profile is not None:
        full_clip_score = normalize_clip_score(cosine_score(crop_emb, reference_profile.full_embedding))
        full_hist_score = histogram_similarity(color_histogram(crop_rgb), reference_profile.full_hist)
        ref_color = reference_profile.dominant_color
        exact_color = color_match_score(ref_color, cand_color)
        profile_sim = color_profile_similarity(reference_profile.reference_color_profile, cand_profile)
        mismatch = severe_color_mismatch(reference_profile.reference_color_profile, cand_profile, ref_color, cand_color)

        if class_name == "person" and reference_profile.torso_crop_rgb is not None:
            torso_emb = image_embedding(cand_torso, clip_model, preprocess, device)
            torso_clip = normalize_clip_score(cosine_score(torso_emb, reference_profile.torso_embedding))
            shirt_hist_score = histogram_similarity(color_histogram(cand_torso), reference_profile.torso_hist)

            # Strict clothing-first score. This is designed for person reference tracking.
            ref_score = (
                0.42 * profile_sim +
                0.26 * exact_color +
                0.18 * shirt_hist_score +
                0.08 * torso_clip +
                0.04 * full_hist_score +
                0.02 * full_clip_score
            )

            if reference_profile.legs_hist is not None and cand_legs is not None:
                legs_hist = histogram_similarity(color_histogram(cand_legs), reference_profile.legs_hist)
                pants_exact = color_match_score(reference_profile.pants_color, cand_pants)
                ref_score = (0.88 * ref_score) + (0.08 * legs_hist) + (0.04 * pants_exact)

            # Absolute rejection: do not track a wrong shirt just because he is the only person.
            if reject_color_mismatch and mismatch:
                ref_score = min(ref_score, 0.12)

        else:
            ref_score = (
                0.35 * full_clip_score +
                0.30 * full_hist_score +
                0.25 * profile_sim +
                0.10 * exact_color
            )
            if reject_color_mismatch and mismatch:
                ref_score = min(ref_score, 0.18)

    if tracking_mode == "Detection Only":
        final = 1.0
    elif tracking_mode == "Text Prompt":
        final = (0.68 * text_score) + (0.32 * prompt_color_score)
    elif tracking_mode == "Reference Image":
        final = ref_score
    else:
        if reference_profile is not None and prompt_embedding is not None:
            if strict_reference:
                final = (0.82 * ref_score) + (0.18 * ((0.68 * text_score) + (0.32 * prompt_color_score)))
                if reject_color_mismatch and mismatch:
                    final = min(final, 0.16)
            else:
                final = (0.58 * ref_score) + (0.42 * ((0.68 * text_score) + (0.32 * prompt_color_score)))
        elif reference_profile is not None:
            final = ref_score
        else:
            final = (0.68 * text_score) + (0.32 * prompt_color_score)

    return {
        "final": float(final),
        "text": float(text_score),
        "reference": float(ref_score),
        "shirt_hist": float(shirt_hist_score),
        "profile_sim": float(profile_sim),
        "exact_color": float(exact_color),
        "candidate_color": cand_color,
        "candidate_pants": cand_pants,
        "reference_color": reference_profile.dominant_color if reference_profile is not None else "none",
        "color_mismatch": bool(mismatch),
    }


def draw_header(frame, status, mode, obj_filter, detections, fps=None):
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], 118), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.70, frame, 0.30, 0)
    cv2.putText(frame, "SMART CITY SURVEILLANCE SYSTEM", (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    cv2.putText(frame, status, (20, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
    line = f"Mode: {mode} | Filter: {obj_filter} | Detections: {detections}"
    if fps is not None:
        line += f" | FPS: {fps:.1f}"
    cv2.putText(frame, line, (20, 103), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 255, 255), 2)
    return frame


def analyze_frame(
    frame_bgr,
    yolo_model,
    clip_bundle,
    prompt_embedding,
    reference_profile,
    class_filter,
    tracking_mode,
    confidence,
    image_size,
    tracker_yaml=None,
    persist=False,
    locked_track_id=None,
    threshold=0.62,
    clip_weight=0.20,
    color_weight=0.80,
    torso_weight=0.95,
    always_follow_best=True,
    reacquire_if_lost=True,
    fps=None,
    show_candidates=True,
    strict_reference=True,
    reject_color_mismatch=True,
    prompt_color_value=None,
):
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    try:
        if persist:
            results = yolo_model.track(frame_bgr, persist=True, conf=confidence, imgsz=image_size, tracker=tracker_yaml, verbose=False)
        else:
            results = yolo_model.predict(frame_bgr, conf=confidence, imgsz=image_size, verbose=False)
    except Exception:
        results = yolo_model.predict(frame_bgr, conf=confidence, imgsz=image_size, verbose=False)

    annotated = frame_bgr.copy()
    candidates = []
    visible_ids = set()

    if results and len(results) > 0:
        result = results[0]
        names = result.names
        if result.boxes is not None:
            for box in result.boxes:
                xyxy = box.xyxy[0].cpu().numpy()
                cls_id = int(box.cls[0].item())
                cls_name = names.get(cls_id, str(cls_id))
                det_conf = float(box.conf[0].item())

                if class_filter != "Any" and cls_name != class_filter:
                    continue

                track_id = None
                if getattr(box, "id", None) is not None:
                    track_id = int(box.id[0].item())
                    visible_ids.add(track_id)

                crop = safe_crop(frame_rgb, xyxy, padding=8)
                if crop is None:
                    continue

                scores = compute_candidate_score(
                    crop_rgb=crop,
                    class_name=cls_name,
                    prompt_embedding=prompt_embedding,
                    reference_profile=reference_profile,
                    clip_bundle=clip_bundle,
                    tracking_mode=tracking_mode,
                    clip_weight=clip_weight,
                    color_weight=color_weight,
                    torso_weight=torso_weight,
                    strict_reference=strict_reference,
                    reject_color_mismatch=reject_color_mismatch,
                    prompt_color_value=prompt_color_value,
                )
                candidates.append({"box": xyxy, "class_name": cls_name, "det_conf": det_conf, "track_id": track_id, "scores": scores})

    candidates.sort(key=lambda x: x["scores"]["final"], reverse=True)
    best = candidates[0] if candidates else None

    best_is_valid = best is not None and best["scores"]["final"] >= threshold
    if tracking_mode == "Detection Only":
        best_is_valid = best is not None

    # Important: never lock a reference target if the score does not pass threshold.
    if locked_track_id is not None:
        locked_candidate = next((c for c in candidates if c["track_id"] == locked_track_id), None)
        if locked_candidate is None or locked_candidate["scores"]["final"] < threshold:
            locked_track_id = None

    if always_follow_best and best_is_valid and best["track_id"] is not None:
        locked_track_id = best["track_id"]
    if locked_track_id is None and best_is_valid and best["track_id"] is not None:
        locked_track_id = best["track_id"]
    if reacquire_if_lost and locked_track_id not in visible_ids and best_is_valid and best["track_id"] is not None:
        locked_track_id = best["track_id"]

    tracked_any = False
    for rank, cand in enumerate(candidates, start=1):
        x1, y1, x2, y2 = map(int, cand["box"])
        tid = cand["track_id"]
        cls = cand["class_name"]
        score = cand["scores"]["final"]

        is_target = False
        if tracking_mode == "Detection Only":
            is_target = True
        elif locked_track_id is not None and tid == locked_track_id and score >= threshold:
            is_target = True
        elif locked_track_id is None and rank == 1 and score >= threshold:
            is_target = True

        if is_target:
            tracked_any = True
            color = (0, 0, 255)
            label = f"TRACKED | {cls} | {score*100:.0f}% | {cand['scores']['candidate_color']}"
            thickness = 4
        else:
            if not show_candidates:
                continue
            color = (255, 190, 0)
            mismatch_text = " | mismatch" if cand["scores"].get("color_mismatch") else ""
            label = f"candidate | {cls} | {score*100:.0f}% | {cand['scores']['candidate_color']}{mismatch_text}"
            thickness = 2

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(annotated, label, (x1, max(30, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)

    if tracking_mode == "Detection Only":
        status = "STATE: DETECTION DEBUG"
    elif tracked_any:
        status = f"STATE: LOCKED ID={locked_track_id if locked_track_id is not None else 'BEST'}"
    elif best is not None:
        status = f"STATE: NO VALID MATCH | BEST {best['scores']['final']*100:.0f}%"
    else:
        status = "STATE: NO DETECTION"

    return draw_header(annotated, status, tracking_mode, class_filter, len(candidates), fps=fps), candidates, locked_track_id


def convert_to_h264(input_path, output_path):
    try:
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg, "-y",
            "-i", str(input_path),
            "-vcodec", "libx264",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-an",
            str(output_path)
        ]
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        return str(output_path)
    except Exception:
        return str(input_path)


class SmartCityVideoProcessor(VideoProcessorBase):
    def __init__(self, yolo_model, clip_bundle, prompt_embedding, reference_profile, class_filter, tracking_mode,
                 confidence, image_size, threshold, clip_weight, color_weight, torso_weight, tracker_yaml,
                 always_follow_best, reacquire_if_lost, show_candidates, strict_reference, reject_color_mismatch, prompt_color_value):
        self.lock = threading.Lock()
        self.yolo_model = yolo_model
        self.clip_bundle = clip_bundle
        self.prompt_embedding = prompt_embedding
        self.reference_profile = reference_profile
        self.class_filter = class_filter
        self.tracking_mode = tracking_mode
        self.confidence = confidence
        self.image_size = image_size
        self.threshold = threshold
        self.clip_weight = clip_weight
        self.color_weight = color_weight
        self.torso_weight = torso_weight
        self.tracker_yaml = tracker_yaml
        self.always_follow_best = always_follow_best
        self.reacquire_if_lost = reacquire_if_lost
        self.show_candidates = show_candidates
        self.strict_reference = strict_reference
        self.reject_color_mismatch = reject_color_mismatch
        self.prompt_color_value = prompt_color_value
        self.locked_track_id = None
        self.last_time = time.time()

    def recv(self, frame):
        frame_bgr = frame.to_ndarray(format="bgr24")
        with self.lock:
            args = dict(
                prompt_embedding=self.prompt_embedding,
                reference_profile=self.reference_profile,
                class_filter=self.class_filter,
                tracking_mode=self.tracking_mode,
                confidence=self.confidence,
                image_size=self.image_size,
                threshold=self.threshold,
                clip_weight=self.clip_weight,
                color_weight=self.color_weight,
                torso_weight=self.torso_weight,
                tracker_yaml=self.tracker_yaml,
                always_follow_best=self.always_follow_best,
                reacquire_if_lost=self.reacquire_if_lost,
                show_candidates=self.show_candidates,
                strict_reference=self.strict_reference,
                reject_color_mismatch=self.reject_color_mismatch,
                prompt_color_value=self.prompt_color_value,
            )

        now = time.time()
        fps = 1.0 / max(now - self.last_time, 1e-6)
        self.last_time = now

        annotated, candidates, locked = analyze_frame(
            frame_bgr=frame_bgr,
            yolo_model=self.yolo_model,
            clip_bundle=self.clip_bundle,
            persist=True,
            locked_track_id=self.locked_track_id,
            fps=fps,
            **args
        )
        self.locked_track_id = locked
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")


def render_data_row(label, value):
    st.markdown(
        f'<div class="data-row"><span class="data-label">{label}</span><span class="data-value">{value}</span></div>',
        unsafe_allow_html=True,
    )


def candidate_table(candidates):
    rows = []
    for i, c in enumerate(candidates, start=1):
        rows.append({
            "rank": i,
            "class": c["class_name"],
            "track_id": c["track_id"],
            "detection": round(c["det_conf"], 3),
            "final_match": round(c["scores"]["final"], 3),
            "text_score": round(c["scores"]["text"], 3),
            "reference_score": round(c["scores"]["reference"], 3),
            "shirt_hist": round(c["scores"]["shirt_hist"], 3),
            "profile_sim": round(c["scores"]["profile_sim"], 3),
            "exact_color": round(c["scores"]["exact_color"], 3),
            "reference_color": c["scores"]["reference_color"],
            "candidate_color": c["scores"]["candidate_color"],
            "color_mismatch": c["scores"]["color_mismatch"],
        })
    return pd.DataFrame(rows)


# =========================
# LAYOUT AND CONTROLS
# =========================
left_col, center_col, right_col = st.columns([1.05, 4.75, 1.45], gap="large")

with left_col:
    st.markdown('<div class="app-title">Smart City Surveillance</div>', unsafe_allow_html=True)
    st.markdown('<div class="app-subtitle">Computer Vision + Data Science Video Processor</div>', unsafe_allow_html=True)

with right_col:
    st.markdown('<div class="source-line">▸ Source: Smart City Surveillance System</div>', unsafe_allow_html=True)
    status_text = "READY" if st.session_state.engine_ready else "IDLE"
    st.markdown(f'<span class="status-pill">{status_text}</span><span class="status-pill">YOLO</span><span class="status-pill">CLIP</span>', unsafe_allow_html=True)
    st.markdown('<div class="control-panel">', unsafe_allow_html=True)
    tab_source, tab_ref, tab_ai = st.tabs(["Source", "Reference", "AI"])

    with tab_source:
        source_mode = st.radio("Input Source", ["Live Camera", "Upload Image", "Upload Video"], index=0)
        uploaded_input_image = None
        uploaded_input_video = None
        if source_mode == "Upload Image":
            uploaded_input_image = st.file_uploader("Upload Input Image", type=["jpg", "jpeg", "png", "webp"], key="uploaded_input_image")
        if source_mode == "Upload Video":
            uploaded_input_video = st.file_uploader("Upload Input Video", type=["mp4", "mov", "avi", "mkv"], key="uploaded_input_video")
            frame_stride = st.slider("Video Frame Stride", 1, 10, 1, help="Use 1 for best tracking.")
        else:
            frame_stride = 1

    with tab_ref:
        tracking_mode = st.selectbox("Target Mode", ["Detection Only", "Text Prompt", "Reference Image", "Text + Reference Image"], index=2)
        prompt = st.text_input("Text Target", value="person with black shirt")
        class_filter = st.selectbox("Object Category", ALL_CLASSES, index=ALL_CLASSES.index("person"))
        uploaded_reference = st.file_uploader("Upload Reference Image", type=["jpg", "jpeg", "png", "webp"], key="uploaded_reference")
        if uploaded_reference is not None:
            st.image(uploaded_reference, caption="Reference Image", use_container_width=True)

    with tab_ai:
        yolo_model_name = st.selectbox("Detection Model", available_models(), index=0)
        clip_choice = st.selectbox("Visual Matching Model", list(CLIP_MODEL_OPTIONS.keys()), index=0)
        tracker_choice = st.selectbox("Tracker", list(TRACKERS.keys()), index=0)
        confidence = st.slider("Detection Confidence", 0.05, 0.90, 0.10, 0.05)
        image_size = st.selectbox("Image Size", [416, 512, 640, 768], index=2)
        threshold = st.slider("Minimum Match To Track", 0.05, 0.95, 0.62, 0.01)
        clip_weight = st.slider("Shape / CLIP Weight", 0.00, 1.00, 0.15, 0.05)
        color_weight = 1.0 - clip_weight
        torso_weight = st.slider("Person Shirt / Body Priority", 0.00, 1.00, 0.95, 0.05)
        strict_reference = st.checkbox("Strict Reference Priority", value=True)
        reject_color_mismatch = st.checkbox("Reject Clothing Color Mismatch", value=True)
        show_candidates = st.checkbox("Show Non-Matching Candidates", value=True)
        always_follow_best = st.checkbox("Sticky Best Match", value=True)
        reacquire_if_lost = st.checkbox("Reacquire If Lost", value=True)

    st.markdown("</div>", unsafe_allow_html=True)

# Model reset when dropdown changes
clip_model_name, clip_pretrained_name = CLIP_MODEL_OPTIONS[clip_choice]
model_signature = f"{yolo_model_name}|{clip_model_name}|{clip_pretrained_name}"
if st.session_state.loaded_model_signature != model_signature:
    st.session_state.loaded_yolo_model = None
    st.session_state.loaded_clip_bundle = None
    st.session_state.loaded_model_signature = None
    st.session_state.engine_ready = False
    st.session_state.reference_profile = None
    st.session_state.reference_signature = None

with right_col:
    if st.button("Prepare AI Engine"):
        with st.spinner("Loading models..."):
            st.session_state.loaded_yolo_model = load_yolo(yolo_model_name)
            st.session_state.loaded_clip_bundle = load_clip_model(clip_model_name, clip_pretrained_name)
            st.session_state.loaded_model_signature = model_signature
            st.session_state.engine_ready = True
            add_log("AI engine prepared.")
        st.success("AI engine ready.")

    if st.button("Reset Engine"):
        st.session_state.loaded_yolo_model = None
        st.session_state.loaded_clip_bundle = None
        st.session_state.loaded_model_signature = None
        st.session_state.engine_ready = False
        st.session_state.reference_profile = None
        st.session_state.reference_signature = None
        add_log("AI engine reset.")
        st.success("Reset completed.")

with left_col:
    st.markdown('<div class="section-title">Data Logs</div>', unsafe_allow_html=True)
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    render_data_row("Input Source", source_mode)
    render_data_row("Status", "READY" if st.session_state.engine_ready else "ENGINE NOT LOADED")
    render_data_row("Target Mode", tracking_mode)
    render_data_row("Object Filter", class_filter)
    render_data_row("Detection Model", yolo_model_name)
    render_data_row("Visual Model", clip_choice.split(":")[0])
    render_data_row("Tracker", tracker_choice)
    render_data_row("Custom Model", "Found" if Path(CUSTOM_MODEL_PATH).exists() else "Not trained yet")
    if st.session_state.reference_profile is not None:
        render_data_row("Reference Class", st.session_state.reference_profile.detected_class)
        render_data_row("Shirt Color", st.session_state.reference_profile.dominant_color)
        render_data_row("Pants Color", st.session_state.reference_profile.pants_color)
    else:
        render_data_row("Reference", "Not uploaded")
    st.markdown("</div>", unsafe_allow_html=True)

if not st.session_state.engine_ready:
    with center_col:
        st.markdown('<div class="warn-box">Click <b>Prepare AI Engine</b> first. Upload Image and Upload Video are in the Source tab on the right.</div>', unsafe_allow_html=True)
        st.markdown('<div class="video-frame">', unsafe_allow_html=True)
        placeholder = np.zeros((720, 1280, 3), dtype=np.uint8)
        cv2.putText(placeholder, "SMART CITY SURVEILLANCE SYSTEM", (210, 340), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 3)
        cv2.putText(placeholder, "NO-FALSE-MATCH REFERENCE MODE READY", (220, 390), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        st.image(placeholder, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with left_col:
        st.markdown('<div class="section-title">Process Log</div>', unsafe_allow_html=True)
        logs = "<br>".join(st.session_state.process_log[-10:]) if st.session_state.process_log else "[System] Waiting for AI engine."
        st.markdown(f'<div class="process-log">{logs}</div>', unsafe_allow_html=True)
    st.stop()

loaded_yolo_model = st.session_state.loaded_yolo_model
loaded_clip_bundle = st.session_state.loaded_clip_bundle
clip_model, preprocess, tokenizer, device = loaded_clip_bundle
if clip_model is None:
    with center_col:
        st.error("OpenCLIP is not installed. Run: ./.venv/bin/python -m pip install open_clip_torch ftfy regex tqdm")
    st.stop()

if uploaded_reference is not None:
    ref_bytes = uploaded_reference.getvalue()
    ref_sig = hashlib.md5(ref_bytes).hexdigest()
    if st.session_state.reference_signature != ref_sig:
        with st.spinner("Analyzing reference image..."):
            st.session_state.reference_profile = build_reference_profile(ref_bytes, class_filter, loaded_yolo_model, loaded_clip_bundle)
            st.session_state.reference_signature = ref_sig
            add_log("Reference image analyzed with no-false-match clothing gate.")

reference_profile = st.session_state.reference_profile
prompt_embedding = encode_text_query(prompt, loaded_clip_bundle)
prompt_color_value = prompt_color(prompt)

with center_col:
    if reference_profile is not None and prompt_color_value and reference_profile.dominant_color != "unknown":
        if color_match_score(reference_profile.dominant_color, prompt_color_value) < 0.25 and tracking_mode == "Text + Reference Image":
            st.warning(
                f"Warning: text says '{prompt_color_value}' but reference shirt looks '{reference_profile.dominant_color}'. "
                "Strict Reference Priority is ON, so the reference image will be trusted more."
            )

with right_col:
    if reference_profile is not None:
        st.markdown('<div class="section-title">Reference Analysis</div>', unsafe_allow_html=True)
        st.image(reference_profile.target_crop_rgb, caption="Detected Person/Object Crop", use_container_width=True)
        if reference_profile.torso_crop_rgb is not None:
            st.image(reference_profile.torso_crop_rgb, caption=f"Strict Shirt Crop: {reference_profile.dominant_color}", use_container_width=True)
        if reference_profile.legs_crop_rgb is not None:
            st.image(reference_profile.legs_crop_rgb, caption=f"Legs Crop: {reference_profile.pants_color}", use_container_width=True)
        st.caption(f"Detected: {reference_profile.detected_class}")
        st.caption(f"Reference shirt color: {reference_profile.dominant_color}")
    else:
        st.info("Upload a reference image for reference matching.")

# Main display
with center_col:
    st.markdown('<div class="video-frame">', unsafe_allow_html=True)

    common_args = dict(
        prompt_embedding=prompt_embedding,
        reference_profile=reference_profile,
        class_filter=class_filter,
        tracking_mode=tracking_mode,
        confidence=confidence,
        image_size=image_size,
        threshold=threshold,
        clip_weight=clip_weight,
        color_weight=color_weight,
        torso_weight=torso_weight,
        always_follow_best=always_follow_best,
        reacquire_if_lost=reacquire_if_lost,
        show_candidates=show_candidates,
        strict_reference=strict_reference,
        reject_color_mismatch=reject_color_mismatch,
        prompt_color_value=prompt_color_value,
    )

    if source_mode == "Live Camera":
        processor_factory = lambda: SmartCityVideoProcessor(
            yolo_model=loaded_yolo_model,
            clip_bundle=loaded_clip_bundle,
            tracker_yaml=TRACKERS[tracker_choice],
            **common_args
        )
        ctx = webrtc_streamer(
            key="smart-city-surveillance-live-camera",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
            video_processor_factory=processor_factory,
            media_stream_constraints={"video": {"width": {"ideal": 1280}, "height": {"ideal": 720}, "frameRate": {"ideal": 30}}, "audio": False},
            async_processing=True,
        )
        if ctx.video_processor:
            with ctx.video_processor.lock:
                for key, value in common_args.items():
                    setattr(ctx.video_processor, key, value)
                ctx.video_processor.tracker_yaml = TRACKERS[tracker_choice]

    elif source_mode == "Upload Image":
        if uploaded_input_image is None:
            st.info("Upload an input image from Source tab.")
            placeholder = np.zeros((720, 1280, 3), dtype=np.uint8)
            cv2.putText(placeholder, "UPLOAD INPUT IMAGE MODE", (350, 360), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
            st.image(placeholder, use_container_width=True)
        else:
            image_bytes = uploaded_input_image.getvalue()
            pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            image_rgb = np.array(pil)
            image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

            if st.button("Process Input Image"):
                annotated, candidates, _ = analyze_frame(
                    frame_bgr=image_bgr, yolo_model=loaded_yolo_model, clip_bundle=loaded_clip_bundle,
                    persist=False, locked_track_id=None, **common_args
                )
                st.session_state.last_image_result = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                st.session_state.last_image_table = candidate_table(candidates) if candidates else pd.DataFrame()
                add_log(f"Input image processed. Detections: {len(candidates)}")

            if st.session_state.last_image_result is not None:
                st.image(st.session_state.last_image_result, caption="Processed Image", use_container_width=True)
                if st.session_state.last_image_table is not None and not st.session_state.last_image_table.empty:
                    st.dataframe(st.session_state.last_image_table, use_container_width=True)
            else:
                st.image(image_rgb, caption="Input Image Preview", use_container_width=True)

    elif source_mode == "Upload Video":
        if uploaded_input_video is None:
            st.info("Upload an input video from Source tab.")
            placeholder = np.zeros((720, 1280, 3), dtype=np.uint8)
            cv2.putText(placeholder, "UPLOAD INPUT VIDEO MODE", (350, 360), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
            st.image(placeholder, use_container_width=True)
        else:
            if st.session_state.processed_video_path is None:
                st.video(uploaded_input_video)

            if st.button("Process Input Video"):
                st.session_state.processed_video_path = None
                st.session_state.raw_video_path = None
                st.session_state.processed_csv_path = None
                st.session_state.last_video_table = None
                st.session_state.last_metrics = None

                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_input_video.name).suffix) as tmp:
                    tmp.write(uploaded_input_video.getvalue())
                    input_path = tmp.name

                stamp = int(time.time())
                raw_output_path = OUTPUT_DIR / f"smart_city_raw_{stamp}.mp4"
                final_output_path = OUTPUT_DIR / f"smart_city_processed_{stamp}.mp4"
                csv_path = OUTPUT_DIR / f"smart_city_results_{stamp}.csv"

                cap = cv2.VideoCapture(input_path)
                if not cap.isOpened():
                    st.error("Could not open uploaded video.")
                else:
                    fps = cap.get(cv2.CAP_PROP_FPS) or 25
                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    writer = cv2.VideoWriter(
                        str(raw_output_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        max(1, fps / frame_stride),
                        (width, height),
                    )

                    progress = st.progress(0)
                    status_box = st.empty()
                    preview_box = st.empty()
                    table_box = st.empty()

                    locked_track_id = None
                    rows = []
                    frame_index = 0
                    processed_frames = 0
                    total_detections = 0
                    valid_tracks = 0
                    best_match_seen = 0.0
                    start_time = time.time()

                    while True:
                        ok, frame_bgr = cap.read()
                        if not ok:
                            break

                        if frame_index % frame_stride == 0:
                            annotated, candidates, locked_track_id = analyze_frame(
                                frame_bgr=frame_bgr, yolo_model=loaded_yolo_model, clip_bundle=loaded_clip_bundle,
                                tracker_yaml=TRACKERS[tracker_choice], persist=True, locked_track_id=locked_track_id,
                                **common_args
                            )
                            writer.write(annotated)
                            processed_frames += 1
                            total_detections += len(candidates)

                            if candidates:
                                best = candidates[0]
                                best_match_seen = max(best_match_seen, best["scores"]["final"])
                                tracked = best["scores"]["final"] >= threshold
                                if tracked:
                                    valid_tracks += 1
                                rows.append({
                                    "frame": frame_index,
                                    "class": best["class_name"],
                                    "track_id": best["track_id"],
                                    "detection": best["det_conf"],
                                    "final_match": best["scores"]["final"],
                                    "text_score": best["scores"]["text"],
                                    "reference_score": best["scores"]["reference"],
                                    "shirt_hist": best["scores"]["shirt_hist"],
                                    "profile_sim": best["scores"]["profile_sim"],
                                    "exact_color": best["scores"]["exact_color"],
                                    "reference_color": best["scores"]["reference_color"],
                                    "candidate_color": best["scores"]["candidate_color"],
                                    "color_mismatch": best["scores"]["color_mismatch"],
                                    "tracked": tracked,
                                })

                            if processed_frames % 5 == 0 or frame_index == 0:
                                preview_box.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Live Processed Preview", use_container_width=True)
                                if rows:
                                    table_box.dataframe(pd.DataFrame(rows[-10:]), use_container_width=True)

                        frame_index += 1
                        progress.progress(min(1.0, frame_index / max(total_frames, 1)))
                        status_box.write(f"Processing frame {frame_index} / {total_frames}")

                    cap.release()
                    writer.release()

                    final_path = convert_to_h264(raw_output_path, final_output_path)

                    df = pd.DataFrame(rows)
                    df.to_csv(csv_path, index=False)

                    elapsed = time.time() - start_time
                    st.session_state.raw_video_path = str(raw_output_path)
                    st.session_state.processed_video_path = str(final_path)
                    st.session_state.processed_csv_path = str(csv_path)
                    st.session_state.last_video_table = df
                    st.session_state.last_metrics = {
                        "frames": processed_frames,
                        "detections": total_detections,
                        "valid_tracks": valid_tracks,
                        "best_match": best_match_seen,
                        "elapsed": elapsed,
                    }

                    add_log(f"Video processed. Frames: {processed_frames}, detections: {total_detections}, valid tracks: {valid_tracks}")
                    st.success("Processed video is ready below. You can play it and download it.")

            if st.session_state.processed_video_path:
                st.markdown("### Processed Detection & Tracking Video")
                st.video(st.session_state.processed_video_path)

                if st.session_state.last_metrics:
                    m = st.session_state.last_metrics
                    c1, c2, c3, c4, c5 = st.columns(5)
                    c1.metric("Frames", m["frames"])
                    c2.metric("Detections", m["detections"])
                    c3.metric("Valid Tracks", m["valid_tracks"])
                    c4.metric("Best Match", f"{m['best_match']*100:.1f}%")
                    c5.metric("Time", f"{m['elapsed']:.1f}s")

                if st.session_state.last_video_table is not None and not st.session_state.last_video_table.empty:
                    st.markdown("### Model Results")
                    st.dataframe(st.session_state.last_video_table, use_container_width=True)
                else:
                    st.warning("No detections were saved. Try Detection Only, Object Category Any, and Detection Confidence 0.05.")

                with open(st.session_state.processed_video_path, "rb") as f:
                    st.download_button("Download Processed Video", f, file_name="smart_city_processed_video.mp4", mime="video/mp4")

                if st.session_state.processed_csv_path:
                    with open(st.session_state.processed_csv_path, "rb") as f:
                        st.download_button("Download Model Results CSV", f, file_name="smart_city_detection_results.csv", mime="text/csv")

    st.markdown("</div>", unsafe_allow_html=True)

bottom_left, bottom_center, bottom_right = st.columns([1.05, 4.75, 1.45], gap="large")
with bottom_left:
    st.markdown('<div class="section-title">State</div>', unsafe_allow_html=True)
    st.markdown(f'<span class="status-pill">{"READY" if st.session_state.engine_ready else "IDLE"}</span>', unsafe_allow_html=True)

with bottom_center:
    st.markdown('<div class="section-title">Process Log</div>', unsafe_allow_html=True)
    logs = "<br>".join(st.session_state.process_log[-10:]) if st.session_state.process_log else "[System] Ready."
    st.markdown(f'<div class="process-log">{logs}</div>', unsafe_allow_html=True)

with bottom_right:
    st.markdown('<div class="section-title">Output</div>', unsafe_allow_html=True)
    st.caption("Processed video, model results, and CSV download appear after processing.")

st.markdown('<div class="footer">Python App • OpenCV • YOLO • CLIP • No-False-Match Reference Mode • Custom Training Ready</div>', unsafe_allow_html=True)
