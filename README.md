# Emotion-Based AI Music Recommendation System

Live emotion detection with webcam, dynamic music recommendation, analytics, feedback learning, and AI emotional insights.

## Python Version
- Python 3.11+

## Install Instructions
1. Install Python 3.11+ and Node.js 20+.
2. Put `kaggle.json` in the project root.
3. Copy `backend/.env.example` to `backend/.env` and set `MONGODB_URI` (and optional `OPENAI_API_KEY`).
4. Install backend dependencies:
   `pip install -r backend/requirements.txt`
5. Install frontend dependencies:
   `cd frontend; npm install`

## Run App
1. Start backend:
   Then run:
   `cd backend; python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload`
   CPU inference mode:
   `cd backend; $env:MODEL_DEVICE='cpu'; python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload`
2. Start frontend:
   `cd frontend; npm run dev`
3. Open:
   `http://localhost:5173`

Notes:
- PowerShell uses `;` and `$env:...`.
- If you use Command Prompt (`cmd`), replace `;` with `&&` and use `set MODEL_DEVICE=cpu`.
- Emotion inference now defaults to a pretrained OpenCV Zoo FER model (`EMOTION_MODEL_BACKEND=auto`) and auto-downloads it on first run.
- To force the old local checkpoint model: set `EMOTION_MODEL_BACKEND=checkpoint`.

## Troubleshooting
- If `/api/v1/emotion/predict` returns:
  `{"detail":"No face detector available. Install mtcnn, retina-face, or ultralytics."}`
  update to the latest code in this repo. The backend now includes an OpenCV Haar Cascade fallback detector, so this 503 should no longer occur when optional detector packages are unavailable.

## Training
- GPU only (mandatory):
  `python ml/train_pipeline.py`
# Music-Recommendation-System-by-Facial-Emotion-Detection
