
@'
# PixelPerfect AI Photo Enhancer

A local AI-powered photo enhancement application built with React, Vite, Flask, Python, and deep-learning image enhancement models.

## Features

- Real-ESRGAN image upscaling
- SwinIR image enhancement
- Fast and quality enhancement modes
- Optional OpenCV face clarity enhancement
- Local CPU-based processing
- React-based user interface
- Flask backend API

## Technologies

### Frontend
- React
- Vite
- JavaScript
- CSS

### Backend
- Python
- Flask
- OpenCV
- PyTorch
- Real-ESRGAN
- SwinIR

## Project Structure

```text
AI-Photo-Enhancer/
├── backend/
│   ├── app.py
│   ├── enhancer.py
│   ├── requirements.txt
│   ├── models/
│   └── third_party/
│       └── SwinIR/
├── frontend/
│   ├── src/
│   ├── public/
│   ├── package.json
│   └── package-lock.json
├── .gitignore
└── README.md
```

## Requirements

Install the following before running the project:

- Python 3.11
- Node.js and npm
- Git
- Visual Studio Code (recommended)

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

Create a virtual environment:

```powershell
py -3.11 -m venv .venv311
```

Activate it:

```powershell
.\.venv311\Scripts\Activate.ps1
```

Install PyTorch CPU packages:

```powershell
python -m pip install torch==2.5.1+cpu torchvision==0.20.1+cpu --index-url https://download.pytorch.org/whl/cpu
```

Install the remaining backend requirements:

```powershell
python -m pip install -r backend/requirements.txt
```

### 3. Download the AI model files

Model weights are not included in this GitHub repository because of their large file sizes.

Place the required model files in these locations:

```text
backend/models/
├── realesrgan/
│   ├── RealESRGAN_x4plus.pth
│   └── realesr-general-x4v3.pth
└── swinir/
    └── 003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth
```

Make sure the downloaded model filenames and folder locations match the paths expected by the backend.

### 4. Install frontend dependencies

Open a second PowerShell terminal:

```powershell
cd frontend
```

Install dependencies:

```powershell
npm install
```

## Running the Application

You must run both the backend and frontend.

### Terminal 1: Start the Flask backend

From the project root:

```powershell
.\.venv311\Scripts\python.exe .\backend\app.py
```

The backend should run at:

http://127.0.0.1:5000

Keep this terminal running.

### Terminal 2: Start the React frontend

Open another terminal:

```powershell
cd frontend
npm run dev
```

Open the frontend URL displayed in the terminal, usually:

http://localhost:5173

Keep this terminal running too.

## How to Use

1. Start the Flask backend.
2. Start the React frontend.
3. Open the frontend in your browser.
4. Upload an image.
5. Select the enhancement mode.
6. Enable optional face clarity if required.
7. Click the Enhance button.
8. Wait for processing to finish.
9. Preview and download the enhanced image.

## Troubleshooting

### Enhance button is disabled

Check the following:

- Make sure an image has been uploaded.
- Make sure the Flask backend is running.
- Check that the frontend can communicate with the backend API.
- Check the browser console and backend terminal for errors.
- Make sure the required model files are present.

### Backend connection error

The frontend cannot process images if it cannot reach the Flask backend.

Make sure the backend is running and that the frontend is configured to use the correct backend API address.

### Model file missing

Download the required model checkpoints and place them in the correct folders under `backend/models/`.

### Important: Running on another computer

This project currently uses local processing.

Anyone who wants to run it on their own computer must:

- Clone or download the GitHub repository.
- Install Python and Node.js.
- Install backend and frontend dependencies.
- Download the required AI model files.
- Start both the backend and frontend terminals.

Opening the GitHub repository alone does not run the application.

The local backend address `127.0.0.1` refers to the computer running the backend. Other users cannot access your computer's local backend through that address.

## Notes

- Image enhancement runs locally using CPU-based processing.
- Processing time depends on image size and computer performance.
- Model checkpoint files are excluded from GitHub.
- No paid AI API is required.

## Author

Developed as a personal AI and software development project.
'@ | Set-Content -Path .\README.md -Encoding UTF8
