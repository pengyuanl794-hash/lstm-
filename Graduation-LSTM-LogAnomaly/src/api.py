from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from src.detector import LogAnomalyDetector

BASE_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = BASE_DIR / "web"

app = FastAPI(title="LSTM Log Anomaly Detection API", version="1.0.0")
detector = LogAnomalyDetector(checkpoints_dir=str(BASE_DIR / "checkpoints"))


@app.get("/")
def index() -> FileResponse:
    html_path = WEB_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="前端页面不存在。")
    return FileResponse(str(html_path))


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/api/detect/file")
async def detect_file(file: UploadFile = File(...), seq_len: Optional[int] = Form(None)) -> dict:
    if not file.filename:
        raise HTTPException(status_code=400, detail="未上传日志文件。")
    content = await file.read()
    text = content.decode("utf-8", errors="ignore")
    lines = text.splitlines()
    return _run_detection(lines, seq_len)


@app.post("/api/detect/text")
def detect_text(payload: dict) -> dict:
    text = payload.get("text", "")
    seq_len = payload.get("seq_len")
    lines = text.splitlines()
    return _run_detection(lines, seq_len)


def _run_detection(lines: list[str], seq_len: Optional[int]) -> dict:
    try:
        result = detector.detect(lines=lines, seq_len=seq_len)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    anomaly_count = sum(1 for row in result.rows if row["is_anomaly"] == 1)
    total_count = len(result.rows)
    return {
        "threshold": result.threshold,
        "seq_len": result.seq_len,
        "total_windows": total_count,
        "anomaly_windows": anomaly_count,
        "anomaly_ratio": (anomaly_count / total_count) if total_count else 0.0,
        "results": result.rows,
    }
