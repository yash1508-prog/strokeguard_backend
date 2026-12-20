# StrokeGuard AI — FastAPI backend

## Included
- `main.py`: FastAPI API with the seven routes used by the Android app.
- `healthcare-dataset-stroke-data.csv`: supplied training dataset.
- `requirements.txt`: Python dependencies.

## Run locally
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```
Open `http://127.0.0.1:8000/docs` to test the API.

## Deploy on Render
Create a **new Web Service** from a backend repository containing these files.
- Language/runtime: Python
- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
- Root directory: leave blank if these files are at the repository root.

After deployment, use the Render HTTPS service URL in the Android app's API Base URL setting.

## Prediction request JSON
```json
{
  "gender": "Female",
  "age": 67,
  "hypertension": 0,
  "heart_disease": 1,
  "ever_married": "Yes",
  "work_type": "Private",
  "residence_type": "Urban",
  "avg_glucose_level": 228.69,
  "bmi": 36.6,
  "smoking_status": "formerly smoked"
}
```
The app may send `Residence_type` with a capital R; both spellings are accepted.

## Important
This is an academic demonstration using a public dataset. It is not a medical device, diagnosis, or clinically validated stroke-risk assessment. Predictions must not be used for medical decisions. The in-memory prediction history resets when the service restarts.
