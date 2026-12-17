
import logging
import os
import tempfile
import uuid
from pathlib import Path

from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
from PIL import Image, ImageOps, UnidentifiedImageError

DATA_DIR = Path(__file__).resolve().parent.parent / "PixelPerfectData"
TEMP_DIR = DATA_DIR / "temp"

TEMP_DIR.mkdir(parents=True, exist_ok=True)

os.environ["TEMP"] = str(TEMP_DIR)
os.environ["TMP"] = str(TEMP_DIR)
tempfile.tempdir = str(TEMP_DIR)

from enhancer import (
    enhance_image,
    REALESRGAN_PATH,
    SWINIR_PATH,
    MAX_IMAGE_PIXELS,
    MAX_OUTPUT_PIXELS,
    MAX_SWINIR_INPUT_PIXELS,
    FAST_SCALE,
    QUALITY_SCALE,
    SWINIR_SCALE,
)

app = Flask(__name__)

UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = DATA_DIR / "enhanced"

for directory in (UPLOAD_DIR, OUTPUT_DIR, TEMP_DIR):
    directory.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_MB = 100

app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

CORS(
    app,
    resources={
        r"/api/*": {
            "origins": [
                "http://localhost:5173",
                "http://127.0.0.1:5173",
            ],
            "expose_headers": [
                "X-Original-Width",
                "X-Original-Height",
                "X-Enhanced-Width",
                "X-Enhanced-Height",
                "X-Face-Restoration",
                "X-Face-Restoration-Note",
                "X-Enhancement-Mode",
                "X-AI-Engine",
                "X-Processing-Time",
                "X-Actual-Scale",
            ],
        }
    },
)


def allowed_file(filename):
    return bool(
        filename
        and "."
        in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


def validate_image(path):
    try:
        with Image.open(path) as image:
            image.verify()

        with Image.open(path) as image:
            width, height = image.size
            image_format = image.format

        if width <= 0 or height <= 0:
            raise ValueError("The image dimensions are invalid.")

        pixels = width * height

        if pixels > MAX_IMAGE_PIXELS:
            raise ValueError(
                f"This image is {pixels / 1_000_000:.2f} MP. "
                f"Maximum supported input is "
                f"{MAX_IMAGE_PIXELS / 1_000_000:.0f} MP."
            )

        if image_format not in ALLOWED_FORMATS:
            raise ValueError(
                "Unsupported image content. Upload JPG, PNG or WEBP."
            )

        return width, height

    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError,
    ) as exc:
        raise ValueError(
            "The uploaded file is not a readable JPG, PNG or WEBP image."
        ) from exc


@app.get("/api/health")
def health():
    realesrgan_available = REALESRGAN_PATH.exists()
    swinir_available = SWINIR_PATH.exists()

    any_engine_available = (
        realesrgan_available or swinir_available
    )

    return jsonify({
        "service": "PixelPerfect AI Photo Enhancer",
        "status": "healthy" if any_engine_available else "unavailable",
        "execution_provider": "CPU",
        "processing_location": "local",

        "engines": {
            "realesrgan": {
                "name": (
                    "Real-ESRGAN x4plus"
                    if REALESRGAN_PATH.name == "RealESRGAN_x4plus.pth"
                    else "Real-ESRGAN general x4v3"
                ),
                "available": realesrgan_available,
                "standard_scale": FAST_SCALE,
                "maximum_scale": QUALITY_SCALE,
                "maximum_input_pixels": MAX_IMAGE_PIXELS,
                "maximum_output_pixels": MAX_OUTPUT_PIXELS,
            },
            "swinir": {
                "name": "SwinIR Real-World x4",
                "available": swinir_available,
                "scale": SWINIR_SCALE,
                "maximum_input_pixels": MAX_SWINIR_INPUT_PIXELS,
                "maximum_output_pixels": MAX_OUTPUT_PIXELS,
                "note": "SwinIR uses native 4x processing in both modes.",
            },
        },

        "modes": {
            "fast": {
                "name": "Standard",
                "realesrgan_scale": FAST_SCALE,
                "description": "Faster 2x Real-ESRGAN upscaling.",
            },
            "quality": {
                "name": "Maximum",
                "realesrgan_scale": QUALITY_SCALE,
                "description": "Higher 4x Real-ESRGAN upscaling.",
            },
        },

        "face_restoration_available": True,
        "face_restoration_engine": "OpenCV Face Clarity Enhancement",
        "face_restoration_maximum_input_pixels": MAX_IMAGE_PIXELS,

        "default_engine": "realesrgan",
        "maximum_upload_size_mb": MAX_UPLOAD_MB,
        "maximum_image_pixels": MAX_IMAGE_PIXELS,
        "maximum_image_megapixels": MAX_IMAGE_PIXELS // 1_000_000,
        "maximum_output_pixels": MAX_OUTPUT_PIXELS,

        "supported_formats": ["JPG", "JPEG", "PNG", "WEBP"],

        "note": (
            "Images are processed locally using CPU-based AI models. "
            "Optional face clarity uses OpenCV image processing. "
            "Processing time depends on image size, selected engine "
            "and enhancement mode."
        ),
    }), 200 if any_engine_available else 503


@app.post("/api/enhance")
def enhance():
    input_path = None
    output_path = None

    try:
        if "image" not in request.files:
            return jsonify({"error": "No image was uploaded."}), 400

        uploaded = request.files["image"]

        if not uploaded or not uploaded.filename:
            return jsonify({"error": "Please select an image."}), 400

        if not allowed_file(uploaded.filename):
            return jsonify({
                "error": "Unsupported format. Upload JPG, JPEG, PNG or WEBP."
            }), 400

        mode = request.form.get("mode", "quality").strip().lower()

        if mode not in {"fast", "quality"}:
            return jsonify({
                "error": "Choose Standard or Maximum enhancement."
            }), 400

        engine = request.form.get("engine", "realesrgan").strip().lower()

        if engine not in {"realesrgan", "swinir"}:
            return jsonify({"error": "Invalid enhancement engine."}), 400

        face_restore = request.form.get(
            "face_restore", "false"
        ).strip().lower() in {"true", "1", "yes", "on"}

        if engine == "realesrgan" and not REALESRGAN_PATH.exists():
            return jsonify({
                "error": "Real-ESRGAN model file is missing."
            }), 503

        if engine == "swinir" and not SWINIR_PATH.exists():
            return jsonify({
                "error": "SwinIR model file is missing."
            }), 503

        uid = uuid.uuid4().hex

        input_path = UPLOAD_DIR / f"{uid}_input"
        output_path = OUTPUT_DIR / f"{uid}_enhanced.png"

        uploaded.save(input_path)

        width, height = validate_image(input_path)
        pixels = width * height

        requested_scale = (
            SWINIR_SCALE
            if engine == "swinir"
            else FAST_SCALE if mode == "fast" else QUALITY_SCALE
        )

        if engine == "swinir" and pixels > MAX_SWINIR_INPUT_PIXELS:
            return jsonify({
                "error": (
                    f"SwinIR supports up to "
                    f"{MAX_SWINIR_INPUT_PIXELS / 1_000_000:.1f} MP "
                    "on this CPU configuration. Select Real-ESRGAN "
                    "for larger images."
                )
            }), 400

        if pixels * requested_scale ** 2 > MAX_OUTPUT_PIXELS:
            max_input = MAX_OUTPUT_PIXELS / (requested_scale ** 2)

            return jsonify({
                "error": (
                    f"This mode supports up to "
                    f"{max_input / 1_000_000:.2f} MP at "
                    f"{requested_scale:.0f}x output. "
                    "Choose Standard mode or use a smaller image."
                )
            }), 400

        app.logger.info(
            "Received %sx%s (%.2f MP), engine=%s, mode=%s, face_restore=%s",
            width,
            height,
            pixels / 1_000_000,
            engine,
            mode,
            face_restore,
        )

        result = enhance_image(
            input_path,
            output_path,
            face_restore=face_restore,
            mode=mode,
            engine=engine,
        )

        if not output_path.exists() or output_path.stat().st_size == 0:
            raise RuntimeError(
                "The enhancement engine did not create a valid output image."
            )

        with Image.open(output_path) as output_image:
            output_image.verify()

        response = send_file(
            output_path,
            mimetype="image/png",
            as_attachment=False,
            download_name="PixelPerfect-Enhanced.png",
            conditional=False,
        )

        headers = {
            "X-Original-Width": result["original_width"],
            "X-Original-Height": result["original_height"],
            "X-Enhanced-Width": result["enhanced_width"],
            "X-Enhanced-Height": result["enhanced_height"],
            "X-Face-Restoration": result["face_restoration"],
            "X-Face-Restoration-Note": result["face_restoration_note"],
            "X-Enhancement-Mode": result["mode"],
            "X-AI-Engine": result["engine"],
            "X-Processing-Time": result["processing_time"],
            "X-Actual-Scale": result["scale"],
        }

        for key, value in headers.items():
            response.headers[key] = str(value)

        def cleanup():
            try:
                if output_path and output_path.exists():
                    output_path.unlink()
            except OSError:
                app.logger.warning(
                    "Could not remove temporary output %s",
                    output_path,
                )

        response.call_on_close(cleanup)

        return response

    except ValueError as exc:
        app.logger.warning("Image validation/processing rejected: %s", exc)
        return jsonify({"error": str(exc)}), 400

    except Exception as exc:
        app.logger.exception("Image enhancement failed")

        if output_path and output_path.exists():
            try:
                output_path.unlink()
            except OSError:
                pass

        return jsonify({"error": f"Enhancement failed: {exc}"}), 500

    finally:
        if input_path and input_path.exists():
            try:
                input_path.unlink()
            except OSError:
                app.logger.warning(
                    "Could not remove temporary upload %s",
                    input_path,
                )


@app.errorhandler(413)
def too_large(_error):
    return jsonify({
        "error": f"Upload exceeds the {MAX_UPLOAD_MB} MB file-size limit."
    }), 413


if __name__ == "__main__":
    print("=" * 58)
    print("PIXELPERFECT AI PHOTO ENHANCER - LOCAL CPU")
    print(f"Maximum input: {MAX_IMAGE_PIXELS / 1_000_000:.0f} MP")
    print(f"Maximum output: {MAX_OUTPUT_PIXELS / 1_000_000:.0f} MP")
    print(f"Maximum upload: {MAX_UPLOAD_MB} MB")
    print(f"Real-ESRGAN available: {REALESRGAN_PATH.exists()}")
    print(f"SwinIR available: {SWINIR_PATH.exists()}")
    print("Face clarity: OpenCV")
    print("Standard Real-ESRGAN: 2x")
    print("Maximum Real-ESRGAN: 4x")
    print("SwinIR: native 4x")
    print("Backend: http://127.0.0.1:5000")
    print("Health: http://127.0.0.1:5000/api/health")
    print("=" * 58)

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=False,
    )
