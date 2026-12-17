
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

REALESRGAN_PATH = (
    REALESRGAN_X4PLUS_PATH
    if REALESRGAN_X4PLUS_PATH.exists()
    else REALESRGAN_GENERAL_PATH
)

MAX_IMAGE_PIXELS = 25_000_000
MAX_OUTPUT_PIXELS = 100_000_000

CPU_THREADS = 4

FAST_SCALE = 2.0
QUALITY_SCALE = 4.0


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("PixelPerfect")

cv2.setNumThreads(CPU_THREADS)
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

REALESRGAN_MODEL = None
GFPGAN_MODEL = None


def configure_torch(torch):
    torch.set_num_threads(CPU_THREADS)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def release_model(model_name=None):
    global REALESRGAN_MODEL

    if model_name is None or model_name == "realesrgan":
        REALESRGAN_MODEL = None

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
        tile=160,
        tile_pad=20,
        pre_pad=0,
        half=False,
        device=torch.device("cpu"),
    )

    logger.info("%s loaded on CPU.", model_name)
    return REALESRGAN_MODEL


def load_gfpgan():
    """Load and cache GFPGAN v1.4 and its face-detection dependencies."""
    global GFPGAN_MODEL

    if GFPGAN_MODEL is not None:
        return GFPGAN_MODEL

    model_path = BASE_DIR / "models" / "gfpgan" / "GFPGANv1.4.pth"
    weights_dir = BASE_DIR.parent / "gfpgan" / "weights"

    if not model_path.exists():
        raise FileNotFoundError(
            f"GFPGAN checkpoint not found: {model_path}"
        )

    required_weights = [
        weights_dir / "detection_Resnet50_Final.pth",
        weights_dir / "parsing_parsenet.pth",
    ]

    missing = [str(p) for p in required_weights if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "GFPGAN face-detection dependencies are missing: "
            + ", ".join(missing)
        )

    import torch
    import torchvision.transforms.functional as functional

    configure_torch(torch)

    # Compatibility fix for BasicSR and older GFPGAN versions.
    sys.modules["torchvision.transforms.functional_tensor"] = functional

    from gfpgan import GFPGANer

    logger.info("Loading GFPGAN v1.4 on CPU.")

    # GFPGAN restores faces at the existing upscaled image dimensions.
    # Its FaceRestoreHelper uses the relative path gfpgan/weights.
    if Path("gfpgan/weights").resolve() != weights_dir.resolve():
        raise RuntimeError(
            "Start the backend from the project root directory "
            "so GFPGAN can locate gfpgan/weights."
        )

    GFPGAN_MODEL = GFPGANer(
        model_path=str(model_path),
        upscale=1,
        arch="clean",
        channel_multiplier=2,
        bg_upsampler=None,
        device=torch.device("cpu"),
    )

    logger.info("GFPGAN v1.4 loaded successfully on CPU.")
    return GFPGAN_MODEL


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

    if engine != "realesrgan":
        raise ValueError("Only Real-ESRGAN is supported.")

    with Image.open(input_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")

    width, height = image.size
    pixels = width * height

    if pixels > MAX_IMAGE_PIXELS:
        raise ValueError("Image exceeds the 25 megapixel input limit.")

    requested_scale = FAST_SCALE if mode == "fast" else QUALITY_SCALE

    if pixels * requested_scale ** 2 > MAX_OUTPUT_PIXELS:
        max_input = int(MAX_OUTPUT_PIXELS / requested_scale ** 2)
        raise ValueError(
            f"This mode supports up to {max_input / 1_000_000:.2f} "
            f"megapixels at {requested_scale:.0f}x."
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
        # Enhance the complete image using Real-ESRGAN.
        output, out_w, out_h, actual_scale = enhance_realesrgan(
            image_bgr,
            requested_scale,
        )

        engine_name = (
            "Real-ESRGAN x4plus"
            if REALESRGAN_PATH == REALESRGAN_X4PLUS_PATH
            else "Real-ESRGAN general x4v3"
        )

        # Restore detected human faces on the already-upscaled image.
        if face_restore:
            try:
                restorer = load_gfpgan()

                _, restored_faces, restored_image = restorer.enhance(
                    output,
                    has_aligned=False,
                    only_center_face=False,
                    paste_back=True,
                    weight=0.5,
                )

                face_count = len(restored_faces)

                if (
                    face_count > 0
                    and restored_image is not None
                    and restored_image.shape[:2] == output.shape[:2]
                ):
                    output = restored_image
                    face_applied = True
                    face_note = (
                        f"GFPGAN v1.4 restored {face_count} "
                        "detected human face(s)."
                    )
                    logger.info("%s", face_note)

                elif face_count == 0:
                    face_note = (
                        "GFPGAN did not detect any faces. "
                        "The upscaled image was retained."
                    )
                    logger.info("%s", face_note)

                else:
                    face_note = (
                        "GFPGAN returned an unexpected image size. "
                        "The upscaled image was retained."
                    )
                    logger.warning("%s", face_note)

            except Exception as error:
                logger.exception("GFPGAN face restoration failed.")
                face_note = (
                    "GFPGAN restoration failed; the upscaled image "
                    f"was retained. Details: {error}"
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
