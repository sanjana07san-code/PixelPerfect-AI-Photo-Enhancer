
import gc
import logging
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent

REALESRGAN_X4PLUS_PATH = BASE_DIR / "models" / "realesrgan" / "RealESRGAN_x4plus.pth"
REALESRGAN_GENERAL_PATH = BASE_DIR / "models" / "realesrgan" / "realesr-general-x4v3.pth"

SWINIR_PATH = (
    BASE_DIR / "models" / "swinir"
    / "003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth"
)
SWINIR_REPO = BASE_DIR / "third_party" / "SwinIR"

REALESRGAN_PATH = (
    REALESRGAN_X4PLUS_PATH
    if REALESRGAN_X4PLUS_PATH.exists()
    else REALESRGAN_GENERAL_PATH
)

MAX_IMAGE_PIXELS = 25_000_000
MAX_OUTPUT_PIXELS = 100_000_000
MAX_SWINIR_INPUT_PIXELS = 1_500_000

CPU_THREADS = 4

FAST_SCALE = 2.0
QUALITY_SCALE = 4.0
SWINIR_SCALE = 4.0

SWINIR_TILE = 64
SWINIR_OVERLAP = 16

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("PixelPerfect")

cv2.setNumThreads(CPU_THREADS)
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

REALESRGAN_MODEL = None
SWINIR_MODEL = None
FACE_CASCADE = None


def configure_torch(torch):
    torch.set_num_threads(CPU_THREADS)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def release_model(model_name=None):
    global REALESRGAN_MODEL, SWINIR_MODEL

    if model_name is None:
        REALESRGAN_MODEL = None
        SWINIR_MODEL = None
    else:
        if model_name != "realesrgan":
            REALESRGAN_MODEL = None
        if model_name != "swinir":
            SWINIR_MODEL = None

    gc.collect()


def load_realesrgan():
    global REALESRGAN_MODEL

    if REALESRGAN_MODEL is not None:
        return REALESRGAN_MODEL

    if not REALESRGAN_PATH.exists():
        raise FileNotFoundError(
            f"Real-ESRGAN model not found: {REALESRGAN_PATH}"
        )

    import torch
    import torchvision.transforms.functional as functional

    configure_torch(torch)
    sys.modules["torchvision.transforms.functional_tensor"] = functional

    from realesrgan import RealESRGANer

    if REALESRGAN_PATH == REALESRGAN_X4PLUS_PATH:
        from basicsr.archs.rrdbnet_arch import RRDBNet

        network = RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=64,
            num_block=23,
            num_grow_ch=32,
            scale=4,
        )
        model_name = "Real-ESRGAN x4plus"
    else:
        from basicsr.archs.srvgg_arch import SRVGGNetCompact

        network = SRVGGNetCompact(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=64,
            num_conv=32,
            upscale=4,
            act_type="prelu",
        )
        model_name = "Real-ESRGAN general x4v3"

    REALESRGAN_MODEL = RealESRGANer(
        scale=4,
        model_path=str(REALESRGAN_PATH),
        model=network,
        tile=128,
        tile_pad=20,
        pre_pad=0,
        half=False,
        device=torch.device("cpu"),
    )

    logger.info("%s loaded on CPU.", model_name)
    return REALESRGAN_MODEL


def load_swinir():
    global SWINIR_MODEL

    if SWINIR_MODEL is not None:
        return SWINIR_MODEL

    if not SWINIR_PATH.exists():
        raise FileNotFoundError(f"SwinIR checkpoint missing: {SWINIR_PATH}")

    network_file = SWINIR_REPO / "models" / "network_swinir.py"
    if not network_file.exists():
        raise FileNotFoundError(f"SwinIR architecture missing: {network_file}")

    import torch

    configure_torch(torch)

    repo_path = str(SWINIR_REPO)
    if repo_path not in sys.path:
        sys.path.insert(0, repo_path)

    from models.network_swinir import SwinIR

    model = SwinIR(
        upscale=4,
        in_chans=3,
        img_size=64,
        window_size=8,
        img_range=1.0,
        depths=[6, 6, 6, 6, 6, 6],
        embed_dim=180,
        num_heads=[6, 6, 6, 6, 6, 6],
        mlp_ratio=2,
        upsampler="nearest+conv",
        resi_connection="1conv",
    )

    try:
        checkpoint = torch.load(
            str(SWINIR_PATH),
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        checkpoint = torch.load(str(SWINIR_PATH), map_location="cpu")

    if "params_ema" not in checkpoint:
        raise RuntimeError("SwinIR checkpoint has no params_ema.")

    model.load_state_dict(checkpoint["params_ema"], strict=True)
    model.eval()
    model.to(torch.device("cpu"))

    SWINIR_MODEL = model

    del checkpoint
    gc.collect()

    logger.info("SwinIR real-world x4 loaded on CPU.")
    return SWINIR_MODEL


def enhance_faces_opencv(image_bgr):
    """
    Mild face clarity enhancement using OpenCV only.
    No generative face model is used.
    """

    global FACE_CASCADE

    if FACE_CASCADE is None:
        cascade_path = (
            Path(cv2.data.haarcascades)
            / "haarcascade_frontalface_default.xml"
        )

        FACE_CASCADE = cv2.CascadeClassifier(str(cascade_path))

        if FACE_CASCADE.empty():
            raise RuntimeError("OpenCV face detector could not be loaded.")

    height, width = image_bgr.shape[:2]

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    min_face_size = max(32, min(width, height) // 20)

    faces = FACE_CASCADE.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(min_face_size, min_face_size),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )

    if len(faces) == 0:
        logger.info("OpenCV face enhancement: no faces detected.")
        return image_bgr, 0, False

    result = image_bgr.copy()
    face_count = 0

    for (x, y, face_width, face_height) in faces:
        # Add a small margin around the detected face.
        margin_x = int(face_width * 0.12)
        margin_y = int(face_height * 0.15)

        x1 = max(0, x - margin_x)
        y1 = max(0, y - margin_y)
        x2 = min(width, x + face_width + margin_x)
        y2 = min(height, y + face_height + margin_y)

        face_crop = result[y1:y2, x1:x2].copy()

        crop_height, crop_width = face_crop.shape[:2]

        if crop_width < 24 or crop_height < 24:
            continue

        # Work on luminance only to preserve natural skin colours.
        lab = cv2.cvtColor(face_crop, cv2.COLOR_BGR2LAB)
        original_l = lab[:, :, 0].copy()

        # Mild local contrast improvement.
        clahe = cv2.createCLAHE(
            clipLimit=1.3,
            tileGridSize=(8, 8),
        )

        enhanced_l = clahe.apply(original_l)

        # Mild noise reduction without aggressively smoothing skin.
        denoised_l = cv2.bilateralFilter(
            enhanced_l,
            d=5,
            sigmaColor=18,
            sigmaSpace=18,
        )

        # Gentle sharpening for facial clarity.
        blurred_l = cv2.GaussianBlur(
            denoised_l,
            (0, 0),
            sigmaX=0.8,
        )

        sharpened_l = cv2.addWeighted(
            denoised_l,
            1.35,
            blurred_l,
            -0.35,
            0,
        )

        # Keep the adjustment subtle.
        processed_l = cv2.addWeighted(
            original_l,
            0.45,
            sharpened_l,
            0.55,
            0,
        )

        # Feathered elliptical mask avoids visible rectangular edges.
        mask = np.zeros(
            (crop_height, crop_width),
            dtype=np.uint8,
        )

        center = (crop_width // 2, int(crop_height * 0.52))

        axes = (
            max(1, int(crop_width * 0.48)),
            max(1, int(crop_height * 0.48)),
        )

        cv2.ellipse(
            mask,
            center,
            axes,
            0,
            0,
            360,
            255,
            -1,
        )

        blur_size = max(3, int(min(crop_width, crop_height) * 0.12))
        if blur_size % 2 == 0:
            blur_size += 1

        mask = cv2.GaussianBlur(
            mask,
            (blur_size, blur_size),
            0,
        )

        alpha = mask.astype(np.float32) / 255.0

        blended_l = (
            original_l.astype(np.float32) * (1.0 - alpha)
            + processed_l.astype(np.float32) * alpha
        )

        lab[:, :, 0] = np.clip(
            blended_l,
            0,
            255,
        ).astype(np.uint8)

        enhanced_crop = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        result[y1:y2, x1:x2] = enhanced_crop
        face_count += 1

    logger.info(
        "OpenCV face enhancement completed for %s face(s).",
        face_count,
    )

    return result, face_count, face_count > 0


def enhance_realesrgan(image_bgr, requested_scale=4.0):
    model = load_realesrgan()

    height, width = image_bgr.shape[:2]
    pixels = width * height

    if pixels <= 0:
        raise ValueError("Invalid input image.")

    scale = min(
        float(requested_scale),
        4.0,
        math.sqrt(MAX_OUTPUT_PIXELS / pixels),
    )

    if scale < 1.0:
        raise ValueError("Image is too large for the output limit.")

    logger.info(
        "Real-ESRGAN processing %sx%s at %.2fx.",
        width, height, scale,
    )

    enhanced, _ = model.enhance(image_bgr, outscale=scale)

    if enhanced is None:
        raise RuntimeError("Real-ESRGAN returned an empty image.")

    out_h, out_w = enhanced.shape[:2]
    return enhanced, out_w, out_h, scale


def _tile_positions(length, tile_size, overlap):
    if length <= tile_size:
        return [0]

    stride = tile_size - overlap
    positions = list(range(0, length - tile_size + 1, stride))

    last = length - tile_size
    if positions[-1] != last:
        positions.append(last)

    return positions


def _make_tile_weights(
    height, width, overlap,
    is_top, is_bottom, is_left, is_right,
):
    weight_y = np.ones(height, dtype=np.float32)
    weight_x = np.ones(width, dtype=np.float32)

    feather = min(overlap * 2, height // 2, width // 2)

    if feather > 0:
        ramp = np.linspace(0.05, 1.0, feather, dtype=np.float32)

        if not is_top:
            weight_y[:feather] = ramp
        if not is_bottom:
            weight_y[-feather:] = ramp[::-1]
        if not is_left:
            weight_x[:feather] = ramp
        if not is_right:
            weight_x[-feather:] = ramp[::-1]

    return np.outer(weight_y, weight_x)


def enhance_swinir(image_bgr):
    import torch

    model = load_swinir()

    height, width = image_bgr.shape[:2]
    pixels = width * height

    if pixels > MAX_SWINIR_INPUT_PIXELS:
        raise ValueError(
            "SwinIR is limited to 1.5 megapixels on this CPU. "
            "Use Real-ESRGAN for larger images."
        )

    output_height = height * 4
    output_width = width * 4

    if output_height * output_width > MAX_OUTPUT_PIXELS:
        raise ValueError("SwinIR output exceeds the output limit.")

    logger.info("SwinIR processing %sx%s using CPU tiles.", width, height)

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    input_tensor = (
        torch.from_numpy(np.ascontiguousarray(image_rgb))
        .permute(2, 0, 1)
        .float()
        .unsqueeze(0)
        .div_(255.0)
    )

    output_sum = np.zeros(
        (output_height, output_width, 3),
        dtype=np.float32,
    )
    weight_sum = np.zeros(
        (output_height, output_width),
        dtype=np.float32,
    )

    ys = _tile_positions(height, SWINIR_TILE, SWINIR_OVERLAP)
    xs = _tile_positions(width, SWINIR_TILE, SWINIR_OVERLAP)

    total_tiles = len(ys) * len(xs)

    try:
        with torch.inference_mode():
            for yi, y in enumerate(ys):
                for xi, x in enumerate(xs):
                    tile = input_tensor[
                        :, :,
                        y:min(y + SWINIR_TILE, height),
                        x:min(x + SWINIR_TILE, width),
                    ]

                    tile_h = tile.shape[2]
                    tile_w = tile.shape[3]

                    pad_h = (8 - tile_h % 8) % 8
                    pad_w = (8 - tile_w % 8) % 8

                    if pad_h or pad_w:
                        tile = torch.nn.functional.pad(
                            tile,
                            (0, pad_w, 0, pad_h),
                            mode="replicate",
                        )

                    prediction = model(tile)
                    prediction = (
                        prediction[0]
                        .permute(1, 2, 0)
                        .float()
                        .cpu()
                        .numpy()
                    )

                    prediction = prediction[
                        :tile_h * 4,
                        :tile_w * 4,
                        :,
                    ]

                    tile_output_h, tile_output_w = prediction.shape[:2]

                    weights = _make_tile_weights(
                        tile_output_h,
                        tile_output_w,
                        SWINIR_OVERLAP * 4,
                        yi == 0,
                        yi == len(ys) - 1,
                        xi == 0,
                        xi == len(xs) - 1,
                    )

                    oy = y * 4
                    ox = x * 4

                    output_sum[
                        oy:oy + tile_output_h,
                        ox:ox + tile_output_w,
                        :,
                    ] += prediction * weights[:, :, None]

                    weight_sum[
                        oy:oy + tile_output_h,
                        ox:ox + tile_output_w,
                    ] += weights

                    del tile, prediction, weights

                    logger.info(
                        "SwinIR tile %s/%s completed.",
                        yi * len(xs) + xi + 1,
                        total_tiles,
                    )

        output_sum /= np.maximum(weight_sum[:, :, None], 1e-8)

        output_rgb = np.clip(
            output_sum * 255.0, 0, 255
        ).round().astype(np.uint8)

        output_bgr = cv2.cvtColor(output_rgb, cv2.COLOR_RGB2BGR)

        del output_rgb

        return output_bgr, output_width, output_height, 4.0

    finally:
        del input_tensor, output_sum, weight_sum, image_rgb
        gc.collect()


def enhance_image(
    input_path,
    output_path,
    face_restore=False,
    mode="quality",
    engine="realesrgan",
):
    started = time.perf_counter()

    input_path = Path(input_path)
    output_path = Path(output_path)

    if mode not in {"fast", "quality"}:
        raise ValueError("Mode must be 'fast' or 'quality'.")

    engine = str(engine).lower().strip()

    if engine not in {"realesrgan", "swinir"}:
        raise ValueError("Engine must be 'realesrgan' or 'swinir'.")

    with Image.open(input_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")

    width, height = image.size
    pixels = width * height

    if pixels > MAX_IMAGE_PIXELS:
        raise ValueError("Image exceeds the 25 megapixel input limit.")

    requested_scale = FAST_SCALE if mode == "fast" else QUALITY_SCALE
    actual_requested_scale = (
        SWINIR_SCALE if engine == "swinir" else requested_scale
    )

    if engine == "swinir" and pixels > MAX_SWINIR_INPUT_PIXELS:
        raise ValueError(
            "SwinIR is limited to 1.5 megapixels. "
            "Select Real-ESRGAN for larger images."
        )

    if pixels * actual_requested_scale ** 2 > MAX_OUTPUT_PIXELS:
        max_input = int(MAX_OUTPUT_PIXELS / actual_requested_scale ** 2)
        raise ValueError(
            f"This mode supports up to {max_input / 1_000_000:.2f} "
            f"megapixels at {actual_requested_scale:.0f}x."
        )

    logger.info(
        "Input: %sx%s | Engine: %s | Mode: %s",
        width, height, engine, mode,
    )

    image_bgr = cv2.cvtColor(
        np.asarray(image),
        cv2.COLOR_RGB2BGR,
    )
    del image

    face_applied = False
    face_count = 0
    face_note = "Not requested"

    try:
        processing_image = image_bgr

        if face_restore:
            try:
                processing_image, face_count, face_applied = (
                    enhance_faces_opencv(image_bgr)
                )

                if face_applied:
                    face_note = (
                        f"OpenCV clarity enhancement applied to "
                        f"{face_count} face(s)."
                    )
                else:
                    face_note = "No faces detected. Original image retained."

            except Exception as error:
                logger.exception("OpenCV face enhancement failed.")
                processing_image = image_bgr
                face_note = f"Face enhancement failed: {error}"

        if engine == "swinir":
            release_model("swinir")
            output, out_w, out_h, actual_scale = enhance_swinir(
                processing_image
            )
            engine_name = "SwinIR Real-World x4"

        else:
            release_model("realesrgan")
            output, out_w, out_h, actual_scale = enhance_realesrgan(
                processing_image,
                requested_scale,
            )
            engine_name = (
                "Real-ESRGAN x4plus"
                if REALESRGAN_PATH == REALESRGAN_X4PLUS_PATH
                else "Real-ESRGAN general x4v3"
            )

        output_path.parent.mkdir(parents=True, exist_ok=True)

        temp_output = output_path.with_name(
            output_path.stem + ".tmp.png"
        )

        try:
            if not cv2.imwrite(str(temp_output), output):
                raise RuntimeError("Could not save enhanced image.")

            temp_output.replace(output_path)

        finally:
            if temp_output.exists():
                temp_output.unlink()

        elapsed = time.perf_counter() - started

        logger.info(
            "Finished %sx%s -> %sx%s in %.2fs.",
            width, height, out_w, out_h, elapsed,
        )

        return {
            "original_width": width,
            "original_height": height,
            "enhanced_width": out_w,
            "enhanced_height": out_h,
            "face_restoration": face_applied,
            "face_count": face_count,
            "face_restoration_note": face_note,
            "engine": engine_name,
            "scale": round(actual_scale, 3),
            "mode": mode,
            "processing_time": round(elapsed, 2),
        }

    finally:
        del image_bgr
        gc.collect()
