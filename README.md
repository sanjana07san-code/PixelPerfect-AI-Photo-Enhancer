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

Frontend:
- React
- Vite
- JavaScript
- CSS

Backend:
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
│   └── third_party/
│       └── SwinIR/
├── frontend/
│   ├── src/
│   ├── public/
│   ├── package.json
│   └── package-lock.json
└── .gitignore