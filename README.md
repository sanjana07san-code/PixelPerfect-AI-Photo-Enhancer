# PixelPerfect AI Photo Enhancer

A local AI-powered photo enhancement application built with React, Vite, Flask, Python, and deep-learning models.

PixelPerfect improves image resolution and visual detail using Real-ESRGAN. It also provides optional human face restoration using GFPGAN v1.4.

## Features

- AI-powered image upscaling using Real-ESRGAN.
- Standard mode with 2x upscaling.
- Maximum mode with 4x upscaling.
- Optional human face restoration using GFPGAN v1.4.
- General image enhancement, including portraits, animals, and other subjects.
- Local CPU-based processing.
- React-based user interface.
- Flask backend API.
- Image preview and enhanced image download.

## Technologies

### Frontend
- React
- Vite
- JavaScript
- CSS

### Backend
- Python 3.11
- Flask
- Flask-CORS
- OpenCV
- Pillow
- NumPy
- PyTorch
- Real-ESRGAN
- GFPGAN
- FaceXLib
- BasicSR

## Project Structure

```text
PixelPerfect-AI-Photo-Enhancer/
|
|-- backend/
|   |-- app.py
|   |-- enhancer.py
|   |-- requirements.txt
|   |
|   |-- models/
|       |-- realesrgan/
|       |   |-- RealESRGAN_x4plus.pth
|       |   |-- realesr-general-x4v3.pth
|       |
|       |-- gfpgan/
|           |-- GFPGANv1.4.pth
|
|-- gfpgan/
|   |-- weights/
|       |-- detection_Resnet50_Final.pth
|       |-- parsing_parsenet.pth
|
|-- frontend/
|   |-- src/
|   |-- public/
|   |-- package.json
|   |-- package-lock.json
|
|-- .gitignore
|-- README.md
```

## Requirements

Install the following before running the project:

- Python 3.11
- Node.js and npm
- Git
- Visual Studio Code (recommended)

A CPU-compatible PyTorch installation is used by this project.

## Installation

### 1. Clone the repository

```powershell
git clone https://github.com/sanjana07san-code/PixelPerfect-AI-Photo-Enhancer.git
```

Open the project folder:

```powershell
cd PixelPerfect-AI-Photo-Enhancer
```

### 2. Set up the Python backend

Create a virtual environment using Python 3.11:

```powershell
py -3.11 -m venv .venv311
```

Activate the environment:

```powershell
.\.venv311\Scripts\Activate.ps1
```

Upgrade pip:

```powershell
python -m pip install --upgrade pip
```

Install the backend dependencies:

```powershell
python -m pip install -r backend/requirements.txt
```

The requirements file specifies the CPU-compatible PyTorch package index and the project dependencies.

### 3. Download the AI model files

Model checkpoints are not included in this GitHub repository because of their large file sizes.

Download the required model weights from their respective official project sources. Follow the applicable model licenses and terms.

#### Real-ESRGAN

Required model files:

- `RealESRGAN_x4plus.pth`
- `realesr-general-x4v3.pth`

Place them inside:

```text
backend/models/realesrgan/
```

The backend prefers `RealESRGAN_x4plus.pth` when it is available. It uses `realesr-general-x4v3.pth` as a fallback.

Official project:
https://github.com/xinntao/Real-ESRGAN

#### GFPGAN

Required model file:

- `GFPGANv1.4.pth`

Place it inside:

```text
backend/models/gfpgan/
```

Official project:
https://github.com/TencentARC/GFPGAN

#### GFPGAN face-detection dependencies

GFPGAN also requires these two weight files:

- `detection_Resnet50_Final.pth`
- `parsing_parsenet.pth`

Place both files inside:

```text
gfpgan/weights/
```

These files are used by the face detection and face parsing components.

The complete folder structure must be:

```text
Project Root/
|
|-- backend/
|   |-- models/
|       |-- realesrgan/
|       |   |-- RealESRGAN_x4plus.pth
|       |   |-- realesr-general-x4v3.pth
|       |
|       |-- gfpgan/
|           |-- GFPGANv1.4.pth
|
|-- gfpgan/
    |-- weights/
        |-- detection_Resnet50_Final.pth
        |-- parsing_parsenet.pth
```

Important: Start the Flask backend from the project root directory so GFPGAN can locate its face-detection weights.

### 4. Install frontend dependencies

Open another PowerShell terminal:

```powershell
cd PixelPerfect-AI-Photo-Enhancer/frontend
```

Install the frontend dependencies:

```powershell
npm install
```

## Running the Application

Both the Flask backend and React frontend must be running.

### Terminal 1: Start the Flask backend

Open PowerShell in the project root:

```powershell
cd PixelPerfect-AI-Photo-Enhancer
```

Run:

```powershell
.\.venv311\Scripts\python.exe .\backend\app.py
```

The backend runs at:

http://127.0.0.1:5000

Keep this terminal open.

### Terminal 2: Start the React frontend

Open another PowerShell terminal:

```powershell
cd PixelPerfect-AI-Photo-Enhancer\frontend
```

Run:

```powershell
npm run dev
```

Open the frontend URL displayed in the terminal, usually:

http://localhost:5173

Keep this terminal open too.

## How to Use

1. Start the Flask backend.
2. Start the React frontend.
3. Open the application in your browser.
4. Upload an image.
5. Select Standard or Maximum enhancement mode.
6. Optionally enable face restoration when using Maximum mode.
7. Click the Enhance button.
8. Wait for the AI processing to finish.
9. Preview and download the enhanced image.

## Enhancement Modes

### Standard Mode

- Uses Real-ESRGAN.
- Produces 2x image upscaling.
- Designed for faster processing.
- Supports up to 25 megapixels of input.

### Maximum Mode

- Uses Real-ESRGAN.
- Produces 4x image upscaling.
- Provides higher-resolution output.
- Supports up to 6.25 megapixels of input.
- Allows optional GFPGAN face restoration.

The actual processing time depends on the input image and computer hardware.

## Face Restoration with GFPGAN

GFPGAN v1.4 is used for optional human face restoration after Real-ESRGAN upscaling.

It uses face detection and face parsing to identify and restore detected human faces.

Important points:

- GFPGAN is intended for human faces, not animal faces.
- Real-ESRGAN handles general image enhancement, including animal images.
- Face restoration is optional.
- Face restoration is available in Maximum mode.
- If no human face is detected or restoration fails, the enhanced Real-ESRGAN image is retained.

## Backend API

The Flask backend provides the following endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Checks backend and model availability |
| POST | `/api/enhance` | Uploads and enhances an image |

The enhancement endpoint accepts an image, enhancement mode, engine selection, and face-restoration setting.

The enhanced image is returned as an image response, with processing information provided through response headers.

## Troubleshooting

### Enhance button is disabled

Check the following:

- Upload an image.
- Make sure the Flask backend is running.
- Make sure Real-ESRGAN is available.
- Check the backend terminal for errors.
- Verify that the required model files exist.

### Backend connection error

Make sure the Flask server is running at:

http://127.0.0.1:5000

Also verify that the frontend API address matches the backend address.

### Model file missing

Check that all required model checkpoints are downloaded and stored in their correct folders.

### GFPGAN face restoration is unavailable

Check that these files exist:

```text
backend/models/gfpgan/GFPGANv1.4.pth

gfpgan/weights/detection_Resnet50_Final.pth

gfpgan/weights/parsing_parsenet.pth
```

Also make sure the backend is started from the project root directory.

### Running on another computer

Anyone who wants to use this project on another computer must:

- Clone the GitHub repository.
- Install Python 3.11 and Node.js.
- Install backend and frontend dependencies.
- Download the required AI model checkpoints.
- Place the model files in the correct directories.
- Start both the backend and frontend.

Cloning the GitHub repository does not automatically download model checkpoints if they are excluded from Git.

The address `127.0.0.1` refers to the local computer running the backend. It does not allow other computers to access your local backend.

## Notes

- Image processing runs locally using the CPU.
- Processing time depends on image dimensions and computer performance.
- Model checkpoint files are excluded from GitHub.
- GFPGAN restores human faces; it is not an animal-face restoration model.
- No paid external AI API is required.

## Author

Developed as the PixelPerfect AI Photo Enhancer project.
