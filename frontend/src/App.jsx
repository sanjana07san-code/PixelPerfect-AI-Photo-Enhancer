
import { useEffect, useRef, useState } from "react";
import {
  WandSparkles,
  Upload,
  Download,
  Sparkles,
  Image as ImageIcon,
  RefreshCw,
  ShieldCheck,
  Zap,
  UserRound,
  Scan,
  X,
  CheckCircle2,
  AlertCircle,
  ArrowDownToLine,
  SlidersHorizontal,
  Cpu
} from "lucide-react";

import "./App.css";

const API_URL = "http://127.0.0.1:5000/api/enhance";
const HEALTH_URL = "http://127.0.0.1:5000/api/health";

const MAX_FILE_SIZE = 100 * 1024 * 1024;
const MAX_IMAGE_PIXELS = 25_000_000;
const MAX_OUTPUT_PIXELS = 100_000_000;
const MAX_SWINIR_INPUT_PIXELS = 1_500_000;

const ALLOWED_TYPES = [
  "image/png",
  "image/jpeg",
  "image/webp"
];

const VALID_EXTENSIONS = [
  "png",
  "jpg",
  "jpeg",
  "webp"
];

function App() {
  const fileInputRef = useRef(null);

  const [uploadedFile, setUploadedFile] = useState(null);
  const [originalPreview, setOriginalPreview] = useState(null);
  const [enhancedPreview, setEnhancedPreview] = useState(null);

  const [originalInfo, setOriginalInfo] = useState(null);
  const [enhancedInfo, setEnhancedInfo] = useState(null);

  const [selectedMode, setSelectedMode] = useState("fast");
  const [selectedEngine, setSelectedEngine] = useState("realesrgan");
  const [faceRestore, setFaceRestore] = useState(false);

  const [engineAvailability, setEngineAvailability] = useState({
    realesrgan: false,
    swinir: false
  });

  const [backendReady, setBackendReady] = useState(false);
  const [loading, setLoading] = useState(false);
  const [dragActive, setDragActive] = useState(false);

  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");

  const [compareValue, setCompareValue] = useState(50);

  useEffect(() => {
    let active = true;

    const checkBackend = async () => {
      try {
        const response = await fetch(HEALTH_URL);
        const data = await response.json();

        if (!active) return;

        setBackendReady(response.ok);

        if (data.engines) {
          setEngineAvailability({
            realesrgan: Boolean(data.engines.realesrgan?.available),
            swinir: Boolean(data.engines.swinir?.available)
          });
        }
      } catch {
        if (active) {
          setBackendReady(false);
        }
      }
    };

    checkBackend();

    const interval = window.setInterval(checkBackend, 15000);

    return () => {
      active = false;
      window.clearInterval(interval);
    };
  }, []);

  useEffect(() => {
    return () => {
      if (originalPreview) {
        URL.revokeObjectURL(originalPreview);
      }

      if (enhancedPreview) {
        URL.revokeObjectURL(enhancedPreview);
      }
    };
  }, [originalPreview, enhancedPreview]);

  const formatFileSize = (bytes) => {
    if (!bytes) return "0 B";

    if (bytes < 1024) return `${bytes} B`;

    if (bytes < 1024 * 1024) {
      return `${(bytes / 1024).toFixed(1)} KB`;
    }

    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  };

  const getProcessingLimits = (engine, mode) => {
    const scale =
      engine === "swinir"
        ? 4
        : mode === "fast"
          ? 2
          : 4;

    const maximumPixels =
      engine === "swinir"
        ? MAX_SWINIR_INPUT_PIXELS
        : Math.min(
            MAX_IMAGE_PIXELS,
            MAX_OUTPUT_PIXELS / (scale * scale)
          );

    return {
      scale,
      maximumPixels
    };
  };

  const handleFile = (file) => {
    if (!file) return;

    setError("");
    setSuccess("");

    const extension = file.name.split(".").pop()?.toLowerCase();

    if (
      !ALLOWED_TYPES.includes(file.type) ||
      !VALID_EXTENSIONS.includes(extension)
    ) {
      setError("Unsupported format. Upload JPG, JPEG, PNG or WEBP.");
      return;
    }

    if (file.size > MAX_FILE_SIZE) {
      setError("Maximum image file size is 100 MB.");
      return;
    }

    if (file.size === 0) {
      setError("The selected image is empty.");
      return;
    }

    const imageURL = URL.createObjectURL(file);
    const image = new window.Image();

    image.onload = () => {
      const pixels = image.naturalWidth * image.naturalHeight;

      if (pixels > MAX_IMAGE_PIXELS) {
        URL.revokeObjectURL(imageURL);
        setError("Maximum supported image resolution is 25 megapixels.");
        return;
      }

      setUploadedFile(file);
      setOriginalPreview(imageURL);
      setEnhancedPreview(null);

      setOriginalInfo({
        name: file.name,
        width: image.naturalWidth,
        height: image.naturalHeight,
        size: file.size,
        pixels,
        type: extension.toUpperCase()
      });

      setEnhancedInfo(null);
      setCompareValue(50);
      setSuccess("");
      setError("");
    };

    image.onerror = () => {
      URL.revokeObjectURL(imageURL);
      setError("Unable to read this image. Please select another file.");
    };

    image.src = imageURL;
  };

  const handleInputChange = (event) => {
    handleFile(event.target.files?.[0]);
    event.target.value = "";
  };

  const handleDragOver = (event) => {
    event.preventDefault();
    setDragActive(true);
  };

  const handleDragLeave = (event) => {
    event.preventDefault();

    if (!event.currentTarget.contains(event.relatedTarget)) {
      setDragActive(false);
    }
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setDragActive(false);

    const file = event.dataTransfer.files?.[0];

    if (file) handleFile(file);
  };

  const handleEngineChange = (engine) => {
    if (loading || !engineAvailability[engine]) return;

    setSelectedEngine(engine);
    setEnhancedPreview(null);
    setEnhancedInfo(null);
    setSuccess("");
    setError("");
  };

  const handleModeChange = (mode) => {
    if (loading) return;

    setSelectedMode(mode);

    if (mode !== "quality") {
      setFaceRestore(false);
    }

    setEnhancedPreview(null);
    setEnhancedInfo(null);
    setSuccess("");
    setError("");
  };

  const handleEnhance = async () => {
    if (!uploadedFile || loading) return;

    if (!backendReady) {
      setError("Backend is not responding. Start the Flask server and try again.");
      return;
    }

    if (!engineAvailability[selectedEngine]) {
      setError("The selected AI engine is unavailable.");
      return;
    }

    if (faceRestore && selectedMode !== "quality") {
      setError("Select Maximum mode to enable face restoration.");
      return;
    }

    const pixels = originalInfo.width * originalInfo.height;

    const limits = getProcessingLimits(selectedEngine, selectedMode);

    if (pixels > limits.maximumPixels) {
      setError(
        selectedEngine === "swinir"
          ? "SwinIR supports images up to 1.5 MP on this CPU configuration. Select Real-ESRGAN for larger images."
          : `This mode supports images up to ${(limits.maximumPixels / 1_000_000).toFixed(2)} MP at ${limits.scale}×. Select Standard mode or use a smaller image.`
      );
      return;
    }

    setLoading(true);
    setError("");
    setSuccess("");
    setEnhancedInfo(null);

    try {
      const formData = new FormData();

      formData.append("image", uploadedFile);
      formData.append("mode", selectedMode);
      formData.append("engine", selectedEngine);
      formData.append("face_restore", String(faceRestore));

      const controller = new AbortController();

      const timeoutId = window.setTimeout(
        () => controller.abort(),
        45 * 60 * 1000
      );

      let response;

      try {
        response = await fetch(API_URL, {
          method: "POST",
          body: formData,
          signal: controller.signal
        });
      } finally {
        window.clearTimeout(timeoutId);
      }

      if (!response.ok) {
        let message = "Image enhancement failed.";

        try {
          const data = await response.json();
          message = data.error || message;
        } catch {
          // Keep default error.
        }

        throw new Error(message);
      }

      const imageBlob = await response.blob();

      if (!imageBlob.type.startsWith("image/")) {
        throw new Error("The backend did not return a valid image.");
      }

      if (imageBlob.size === 0) {
        throw new Error("The enhanced image is empty.");
      }

      const enhancedURL = URL.createObjectURL(imageBlob);

      const width = response.headers.get("X-Enhanced-Width");
      const height = response.headers.get("X-Enhanced-Height");

      const engine = response.headers.get("X-AI-Engine") ||
        (selectedEngine === "swinir"
          ? "SwinIR Real-World x4"
          : "Real-ESRGAN");

      const processingTime = response.headers.get("X-Processing-Time");

      const actualFaceRestore =
        response.headers.get("X-Face-Restoration") === "True";

      const faceRestorationNote =
        response.headers.get("X-Face-Restoration-Note") ||
        (actualFaceRestore
          ? "Face restoration applied."
          : "Face restoration not applied.");

      const actualScale = response.headers.get("X-Actual-Scale");

      setEnhancedPreview((previous) => {
        if (previous) URL.revokeObjectURL(previous);
        return enhancedURL;
      });

      setEnhancedInfo({
        width: width ? Number(width) : null,
        height: height ? Number(height) : null,
        size: imageBlob.size,
        engine,
        mode: selectedMode,
        faceRestoration: actualFaceRestore,
        faceRestorationNote,
        actualScale: actualScale ? Number(actualScale) : null,
        processingTime: processingTime ? Number(processingTime) : null
      });

      setCompareValue(50);
      setSuccess(`Enhancement completed using ${engine}.`);

    } catch (err) {
      console.error("Enhancement error:", err);

      if (err?.name === "AbortError") {
        setError("Processing exceeded the 45-minute browser limit. Try a smaller image.");
      } else if (err instanceof TypeError) {
        setError("Cannot connect to the backend. Check the Flask terminal and confirm both servers are running.");
      } else {
        setError(err.message || "Something went wrong.");
      }

    } finally {
      setLoading(false);
    }
  };

  const handleDownload = () => {
    if (!enhancedPreview) return;

    const link = document.createElement("a");
    link.href = enhancedPreview;
    link.download = "PixelPerfect-Enhanced.png";

    document.body.appendChild(link);
    link.click();
    link.remove();
  };

  const handleReset = () => {
    if (loading) return;

    setUploadedFile(null);
    setOriginalPreview(null);
    setEnhancedPreview(null);
    setOriginalInfo(null);
    setEnhancedInfo(null);

    setSelectedMode("fast");
    setSelectedEngine("realesrgan");
    setFaceRestore(false);

    setError("");
    setSuccess("");
    setCompareValue(50);

    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  const engineLabel =
    selectedEngine === "swinir"
      ? "SwinIR Real-World x4"
      : "Real-ESRGAN";

  const currentLimits = getProcessingLimits(
    selectedEngine,
    selectedMode
  );

  const processingMessage =
    selectedEngine === "swinir"
      ? "SwinIR is reconstructing image details using CPU tiles. This engine always uses 4× processing and can take longer."
      : selectedMode === "fast"
        ? "Real-ESRGAN is enhancing your image with faster 2× AI upscaling."
        : "Real-ESRGAN is enhancing your image with maximum 4× AI upscaling.";

  return (
    <div className="app">
      <header className="navbar">
        <a href="#" className="logo">
          <span className="logo-icon">
            <WandSparkles size={23} />
          </span>
          <span>
            Pixel<span className="highlight">Perfect</span>
          </span>
        </a>

        <div className="nav-center">
          <span>AI PHOTO ENHANCER</span>
        </div>

        <div className="nav-right">
          <span className={`online-dot ${backendReady ? "" : "offline-dot"}`}></span>
          <span>{backendReady ? "AI Backend Ready" : "Backend Offline"}</span>
        </div>
      </header>

      <main className="main-container">
        <section className="hero">
          <div className="hero-badge">
            <Sparkles size={15} />
            INTELLIGENT IMAGE RESTORATION
          </div>

          <h1>
            Bring Your Photos
            <br />
            <span>Back to Life.</span>
          </h1>

          <p>
            Transform blurry, pixelated and low-resolution
            images into clearer photographs using
            local AI image enhancement.
          </p>

          <div className="hero-features">
            <span><CheckCircle2 size={15} /> AI Image Upscaling</span>
            <span><CheckCircle2 size={15} /> Face Restoration</span>
            <span><CheckCircle2 size={15} /> High-Resolution Export</span>
          </div>
        </section>

        <section className="workspace">
          <div className="workspace-heading">
            <div>
              <span className="section-label">IMAGE WORKSPACE</span>
              <h2>Enhance your image</h2>
              <p>Upload an image to begin your enhancement.</p>
            </div>

            {uploadedFile && (
              <button
                className="reset-button"
                onClick={handleReset}
                disabled={loading}
              >
                <RefreshCw size={15} />
                Start over
              </button>
            )}
          </div>

          <div
            className={`upload-zone ${dragActive ? "drag-active" : ""} ${originalPreview ? "has-image" : ""}`}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            onClick={() => {
              if (!loading) fileInputRef.current?.click();
            }}
            onKeyDown={(event) => {
              if (
                (event.key === "Enter" || event.key === " ") &&
                !loading
              ) {
                event.preventDefault();
                fileInputRef.current?.click();
              }
            }}
            role="button"
            tabIndex={0}
            aria-label="Upload or drag and drop an image"
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".png,.jpg,.jpeg,.webp,image/png,image/jpeg,image/webp"
              onChange={handleInputChange}
              hidden
              disabled={loading}
            />

            {originalPreview ? (
              <div className="selected-file">
                <div className="selected-file-icon">
                  <ImageIcon size={24} />
                </div>

                <div className="selected-file-info">
                  <strong>{originalInfo?.name}</strong>
                  <span>
                    {originalInfo?.width} × {originalInfo?.height}
                    {" · "}
                    {formatFileSize(originalInfo?.size || 0)}
                    {" · "}
                    {originalInfo?.type}
                  </span>
                </div>

                <span className="file-ready">
                  <CheckCircle2 size={16} />
                  Ready
                </span>

                <span className="replace-hint">Click to replace</span>
              </div>
            ) : (
              <div className="upload-content">
                <div className="upload-icon">
                  <Upload size={30} />
                </div>

                <h3>
                  {dragActive
                    ? "Drop your image here"
                    : "Drag and drop your image here"}
                </h3>

                <p>
                  or <span>browse files</span> from your computer
                </p>

                <div className="format-tags">
                  <span>PNG</span>
                  <span>JPG</span>
                  <span>JPEG</span>
                  <span>WEBP</span>
                </div>

                <small>
                  Maximum file size: 100 MB · Up to 25 megapixels
                </small>
              </div>
            )}
          </div>

          <div className="settings-card">
            <div className="settings-heading">
              <div className="settings-title">
                <SlidersHorizontal size={18} />
                <div>
                  <h3>Enhancement settings</h3>
                  <p>Configure your AI processing engine and settings.</p>
                </div>
              </div>

              <span className="settings-tag">AI SETTINGS</span>
            </div>

            <div className="settings-options">
              <div className="setting-option">
                <div className="setting-icon"><Zap size={19} /></div>

                <div className="setting-description">
                  <strong>Real-ESRGAN</strong>
                  <span>
                    General-purpose AI enhancement with 2× Standard and 4× Maximum upscaling.
                  </span>
                </div>

                <button
                  type="button"
                  className="mode-select-button"
                  onClick={() => handleEngineChange("realesrgan")}
                  disabled={loading || !engineAvailability.realesrgan}
                  aria-pressed={selectedEngine === "realesrgan"}
                >
                  {!engineAvailability.realesrgan
                    ? "Unavailable"
                    : selectedEngine === "realesrgan"
                      ? "Selected"
                      : "Select"}
                </button>
              </div>

              <div className="setting-divider"></div>

              <div className="setting-option">
                <div className="setting-icon"><Sparkles size={19} /></div>

                <div className="setting-description">
                  <strong>SwinIR Real-World</strong>
                  <span>
                    Alternative restoration model. Native 4× processing, limited to 1.5 MP input on this CPU setup.
                  </span>
                </div>

                <button
                  type="button"
                  className="mode-select-button"
                  onClick={() => handleEngineChange("swinir")}
                  disabled={loading || !engineAvailability.swinir}
                  aria-pressed={selectedEngine === "swinir"}
                >
                  {!engineAvailability.swinir
                    ? "Unavailable"
                    : selectedEngine === "swinir"
                      ? "Selected"
                      : "Select"}
                </button>
              </div>

              <div className="setting-divider"></div>

              <div className="setting-option">
                <div className="setting-icon"><Cpu size={19} /></div>

                <div className="setting-description">
                  <strong>Processing engine</strong>
                  <span>{engineLabel}</span>
                </div>

                <span className="enabled-label">
                  <CheckCircle2 size={14} />
                  {engineAvailability[selectedEngine] ? "Available" : "Unavailable"}
                </span>
              </div>

              <div className="setting-divider"></div>

              <div className="setting-option">
                <div className="setting-icon"><Zap size={19} /></div>

                <div className="setting-description">
                  <strong>Standard mode</strong>
                  <span>
                    {selectedEngine === "swinir"
                      ? "SwinIR remains at native 4×. This setting does not change its scale."
                      : "Faster 2× Real-ESRGAN upscaling. Supports up to 25 MP input."}
                  </span>
                </div>

                <button
                  type="button"
                  className="mode-select-button"
                  onClick={() => handleModeChange("fast")}
                  disabled={loading}
                  aria-pressed={selectedMode === "fast"}
                >
                  {selectedMode === "fast" ? "Selected" : "Select"}
                </button>
              </div>

              <div className="setting-divider"></div>

              <div className="setting-option">
                <div className="setting-icon"><Sparkles size={19} /></div>

                <div className="setting-description">
                  <strong>Maximum mode</strong>
                  <span>
                    {selectedEngine === "swinir"
                      ? "SwinIR remains at native 4× processing."
                      : "Higher 4× Real-ESRGAN upscaling. Supports up to 6.25 MP input."}
                  </span>
                </div>

                <button
                  type="button"
                  className="mode-select-button"
                  onClick={() => handleModeChange("quality")}
                  disabled={loading}
                  aria-pressed={selectedMode === "quality"}
                >
                  {selectedMode === "quality" ? "Selected" : "Select"}
                </button>
              </div>

              <div className="setting-divider"></div>

              <label className="setting-option face-setting">
                <div className="setting-icon"><UserRound size={19} /></div>

                <div className="setting-description">
                  <strong>Face Restoration</strong>
                  <span>
                    GFPGAN v1.4 — restores detected faces after upscaling. Availability depends on the upscaled image size.
                  </span>
                </div>

                <input
                  className="toggle-input"
                  type="checkbox"
                  checked={faceRestore}
                  onChange={(event) => setFaceRestore(event.target.checked)}
                  disabled={
                    loading ||
                    selectedMode !== "quality" ||
                    !originalInfo
                  }
                />

                <span className="toggle-switch"></span>
              </label>

              <div className="setting-divider"></div>

              <div className="setting-option">
                <div className="setting-icon"><Scan size={19} /></div>

                <div className="setting-description">
                  <strong>Local image processing</strong>
                  <span>Your image is processed on your own computer.</span>
                </div>

                <span className="enabled-label">
                  <CheckCircle2 size={14} />
                  Enabled
                </span>
              </div>
            </div>

            <div className="settings-heading">
              <div className="settings-title">
                <Cpu size={18} />
                <div>
                  <h3>Current processing limits</h3>
                  <p>Limits depend on the selected engine and mode.</p>
                </div>
              </div>
            </div>

            <div className="result-details">
              <div>
                <span>Upscaling</span>
                <strong>{currentLimits.scale}×</strong>
              </div>

              <div>
                <span>Maximum input</span>
                <strong>{(currentLimits.maximumPixels / 1_000_000).toFixed(2)} MP</strong>
              </div>

              <div>
                <span>Maximum output</span>
                <strong>100 MP</strong>
              </div>

              <div>
                <span>Face restoration</span>
                <strong>After upscaling</strong>
              </div>
            </div>
          </div>

          <div className="enhance-action">
            <button
              className="enhance-button"
              onClick={handleEnhance}
              disabled={
                !uploadedFile ||
                loading ||
                !backendReady ||
                !engineAvailability[selectedEngine]
              }
            >
              {loading ? (
                <>
                  <RefreshCw className="spin" size={20} />
                  Enhancing your image...
                </>
              ) : (
                <>
                  <Sparkles size={20} />
                  Enhance Image
                </>
              )}
            </button>

            <p>
              <ShieldCheck size={14} />
              Your images are processed locally by your AI backend.
            </p>
          </div>

          {loading && (
            <div className="processing-card" role="status">
              <div className="processing-icon">
                <Sparkles size={23} />
              </div>

              <div>
                <strong>AI is enhancing your image</strong>
                <p>
                  {faceRestore
                    ? `${processingMessage} GFPGAN will restore detected faces after upscaling.`
                    : processingMessage}
                </p>
              </div>

              <RefreshCw className="spin processing-spinner" size={20} />
            </div>
          )}

          {error && (
            <div className="message error-message" role="alert">
              <AlertCircle size={19} />
              <span>{error}</span>
              <button onClick={() => setError("")} aria-label="Dismiss error">
                <X size={17} />
              </button>
            </div>
          )}

          {success && (
            <div className="message success-message" role="status">
              <CheckCircle2 size={19} />
              <span>{success}</span>
            </div>
          )}

          {(originalPreview || enhancedPreview) && (
            <section className="results-section">
              <div className="results-heading">
                <div>
                  <span className="section-label">RESULT PREVIEW</span>
                  <h2>Image comparison</h2>
                  <p>Compare your original and enhanced images.</p>
                </div>

                {enhancedPreview && (
                  <span className="result-ready">
                    <CheckCircle2 size={15} />
                    Enhancement complete
                  </span>
                )}
              </div>

              <div className="comparison-grid">
                <div className="image-card">
                  <div className="card-header">
                    <div>
                      <span className="card-number">01</span>
                      <strong>Original image</strong>
                    </div>
                    <span className="original-badge">ORIGINAL</span>
                  </div>

                  <div className="image-frame">
                    <img src={originalPreview} alt="Original uploaded image" />
                  </div>

                  <div className="image-metadata">
                    <span>Original resolution</span>
                    <strong>{originalInfo?.width} × {originalInfo?.height}</strong>
                  </div>
                </div>

                <div className="image-card enhanced-card">
                  <div className="card-header">
                    <div>
                      <span className="card-number">02</span>
                      <strong>Enhanced image</strong>
                    </div>

                    <span className="enhanced-badge">
                      <Sparkles size={12} />
                      AI ENHANCED
                    </span>
                  </div>

                  <div className="image-frame">
                    {enhancedPreview ? (
                      <img src={enhancedPreview} alt="AI enhanced image" />
                    ) : (
                      <div className="preview-placeholder">
                        <Sparkles size={31} />
                        <span>Your enhanced image appears here</span>
                      </div>
                    )}
                  </div>

                  <div className="image-metadata">
                    <span>Enhanced resolution</span>
                    <strong>
                      {enhancedInfo?.width && enhancedInfo?.height
                        ? `${enhancedInfo.width} × ${enhancedInfo.height}`
                        : "Waiting for enhancement"}
                    </strong>
                  </div>
                </div>
              </div>

              {enhancedPreview && (
                <div className="slider-comparison">
                  <div className="slider-heading">
                    <div>
                      <h3>Before & after comparison</h3>
                      <p>Move the slider to compare both images.</p>
                    </div>
                  </div>

                  <div className="comparison-stage">
                    <img
                      className="comparison-original"
                      src={originalPreview}
                      alt="Original comparison"
                    />

                    <div
                      className="comparison-enhanced-layer"
                      style={{
                        clipPath: `inset(0 ${100 - compareValue}% 0 0)`
                      }}
                    >
                      <img src={enhancedPreview} alt="Enhanced comparison" />
                    </div>

                    <div
                      className="comparison-divider"
                      style={{ left: `${compareValue}%` }}
                    >
                      <span><ArrowDownToLine size={15} /></span>
                    </div>

                    <span className="comparison-label before-label">ENHANCED</span>
                    <span className="comparison-label after-label">ORIGINAL</span>
                  </div>

                  <input
                    className="comparison-range"
                    type="range"
                    min="0"
                    max="100"
                    value={compareValue}
                    onChange={(event) => setCompareValue(Number(event.target.value))}
                    aria-label="Before and after comparison"
                  />
                </div>
              )}

              {enhancedPreview && (
                <div className="result-details">
                  <div>
                    <span>Output format</span>
                    <strong>PNG</strong>
                  </div>

                  <div>
                    <span>Output file size</span>
                    <strong>{formatFileSize(enhancedInfo?.size || 0)}</strong>
                  </div>

                  <div>
                    <span>AI engine</span>
                    <strong>
                      {enhancedInfo?.engine || "—"}
                      {enhancedInfo?.actualScale
                        ? ` · ${enhancedInfo.actualScale.toFixed(2)}× output`
                        : ""}
                    </strong>
                  </div>

                  <div>
                    <span>Processing time</span>
                    <strong>
                      {enhancedInfo?.processingTime != null
                        ? `${enhancedInfo.processingTime.toFixed(2)} sec`
                        : "—"}
                    </strong>
                  </div>

                  <div>
                    <span>Face restoration</span>
                    <strong>
                      {enhancedInfo?.faceRestoration ? "Applied" : "Not applied"}
                    </strong>
                    {enhancedInfo?.faceRestorationNote && (
                      <small>{enhancedInfo.faceRestorationNote}</small>
                    )}
                  </div>
                </div>
              )}

              {enhancedPreview && (
                <div className="download-section">
                  <div>
                    <CheckCircle2 size={22} />
                    <div>
                      <strong>Your enhanced image is ready</strong>
                      <p>Download your enhanced image in PNG format.</p>
                    </div>
                  </div>

                  <button className="download-button" onClick={handleDownload}>
                    <Download size={18} />
                    Download Image
                  </button>
                </div>
              )}
            </section>
          )}
        </section>

        <section className="benefits">
          <div className="benefit-item">
            <div className="benefit-icon"><Zap size={21} /></div>
            <div>
              <strong>AI-powered upscaling</strong>
              <p>Increase image resolution with AI.</p>
            </div>
          </div>

          <div className="benefit-item">
            <div className="benefit-icon"><UserRound size={21} /></div>
            <div>
              <strong>Face restoration</strong>
              <p>Optional restoration for detected faces.</p>
            </div>
          </div>

          <div className="benefit-item">
            <div className="benefit-icon"><ShieldCheck size={21} /></div>
            <div>
              <strong>Local processing</strong>
              <p>Your images stay on your computer.</p>
            </div>
          </div>
        </section>

        <footer className="footer">
          <div className="footer-logo">
            <WandSparkles size={17} />
            PixelPerfect
          </div>

          <p>© 2026 PixelPerfect. AI-powered image enhancement.</p>

          <span>Powered by Real-ESRGAN, SwinIR and GFPGAN</span>
        </footer>
      </main>
    </div>
  );
}

export default App;
