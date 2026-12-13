from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List
import sqlite3
from datetime import datetime
from model import predict_score, model_metrics

DB_PATH = "edupredict.db"

app = FastAPI(title="EduPredict API", version="1.0.0")

# For a deployed app, replace "*" with your Lovable frontend domain.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

class StudentInput(BaseModel):
    student_name: str = Field(min_length=1, max_length=100)
    attendance: float = Field(ge=0, le=100)
    study_hours: float = Field(ge=0, le=16)
    previous_marks: float = Field(ge=0, le=100)
    assignment_score: float = Field(ge=0, le=100)
    sleep_hours: float = Field(ge=0, le=16)

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_name TEXT NOT NULL,
                attendance REAL NOT NULL,
                study_hours REAL NOT NULL,
                previous_marks REAL NOT NULL,
                assignment_score REAL NOT NULL,
                sleep_hours REAL NOT NULL,
                predicted_marks REAL NOT NULL,
                category TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.commit()

@app.on_event("startup")
def startup():
    init_db()

@app.get("/")
def root():
    return {"message": "EduPredict API is running", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/model-info")
def model_info():
    return {
        "model": "RandomForestRegressor",
        "training_data": "Synthetic demonstration dataset",
        "metrics": model_metrics()
    }

def category_for(score: float) -> str:
    if score >= 75:
        return "High"
    if score >= 50:
        return "Moderate"
    return "Needs Improvement"

def recommendations(data: StudentInput, score: float) -> List[str]:
    tips = []
    if data.attendance < 75:
        tips.append("Improve attendance and try to attend at least 75% of classes.")
    if data.study_hours < 2:
        tips.append("Build a regular study routine and gradually aim for 2–3 focused hours daily.")
    if data.previous_marks < 50:
        tips.append("Revise foundational topics and solve previous examination questions.")
    if data.assignment_score < 60:
        tips.append("Submit assignments on time and ask teachers about topics you find difficult.")
    if data.sleep_hours < 7:
        tips.append("Maintain a healthy sleep routine; most students benefit from 7–9 hours.")
    if not tips:
        tips.append("Maintain your current study habits and revise each subject weekly.")
    if score < 50:
        tips.append("Create a weekly improvement plan and review progress with a teacher.")
    elif score >= 75:
        tips.append("Continue your consistent preparation and attempt challenging practice questions.")
    return tips

@app.post("/predict")
def create_prediction(data: StudentInput):
    try:
        score = round(float(predict_score([
            data.attendance,
            data.study_hours,
            data.previous_marks,
            data.assignment_score,
            data.sleep_hours
        ])), 1)
        score = max(0.0, min(100.0, score))
        category = category_for(score)
        tips = recommendations(data, score)

        with get_db() as conn:
            cur = conn.execute("""
                INSERT INTO predictions (
                    student_name, attendance, study_hours, previous_marks,
                    assignment_score, sleep_hours, predicted_marks,
                    category, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                data.student_name, data.attendance, data.study_hours,
                data.previous_marks, data.assignment_score, data.sleep_hours,
                score, category, datetime.utcnow().isoformat()
            ))
            prediction_id = cur.lastrowid
            conn.commit()

        return {
            "id": prediction_id,
            "student_name": data.student_name,
            "predicted_marks": score,
            "performance_category": category,
            "recommendations": tips,
            "disclaimer": "This is an educational estimate from a demonstration model, not an official result."
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(exc)}")

@app.get("/students")
def get_students():
    with get_db() as conn:
        rows = conn.execute("""
            SELECT id, student_name, predicted_marks, category, created_at
            FROM predictions ORDER BY id DESC LIMIT 100
        """).fetchall()
    return [dict(row) for row in rows]

@app.get("/students/{student_id}")
def get_student(student_id: int):
    with get_db() as conn:
        row = conn.execute("SELECT * FROM predictions WHERE id = ?", (student_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Prediction record not found")
    return dict(row)
