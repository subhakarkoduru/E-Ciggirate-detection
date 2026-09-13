from fastapi import FastAPI, WebSocket, HTTPException, UploadFile, File
from fastapi.responses import FileResponse
import cv2
import numpy as np
import os
from starlette.websockets import WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import base64
import json
import ultralytics
from typing import List
from ultralytics import YOLO
from typing import List, Optional
from pydantic import BaseModel, Field
import logging
from typing import Optional
from passlib.context import CryptContext
import psycopg2
from psycopg2 import sql
import boto3
from botocore.exceptions import NoCredentialsError, PartialCredentialsError
from fastapi import FastAPI, WebSocket, HTTPException, UploadFile, File, Response, Request, Depends
from jose import jwt, JWTError
from datetime import datetime, timedelta, timezone, date

# Password hashing context
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# Database connection setup
conn = psycopg2.connect(
    dbname="logindb",
    user="postgres",
    password="123456",
    host="localhost",
    port="5432"
)

app = FastAPI()

S3_BUCKET_NAME = "eciggirate-detection"  # Replace with your S3 bucket name
S3_REGION = "us-east-1" 
ALLOWED_EXTENSIONS = {"txt", "pdf", "png", "jpg", "jpeg", "gif"}              # Replace with your AWS region (e.g., "us-east-1")
JWT_SECRET = os.environ["JWT_SECRET"]   # set a long random env var
JWT_ALGO = "HS256"
JWT_EXPIRE_HOURS = 24

# Initialize S3 client (no credentials needed when using IAM role)
s3_client = boto3.client('s3', region_name=S3_REGION)
# ---- Bedrock chatbot config ----
BEDROCK_KB_ID = os.environ["BEDROCK_KB_ID"]
BEDROCK_MODEL_ARN = os.environ["BEDROCK_MODEL_ARN"]
BEDROCK_REGION = os.environ.get("BEDROCK_REGION", "us-east-1")

bedrock_agent_runtime = boto3.client("bedrock-agent-runtime", region_name=BEDROCK_REGION)

logger = logging.getLogger("chat")
logging.basicConfig(level=logging.INFO)
origins = [
    "*",  # Client's origin
]

# Add middleware to allow cross-origin requests from your client.
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,  # Allows all origins from the origins list.
    allow_credentials=True,
    allow_methods=["*"],    # Allows all methods.
    allow_headers=["*"],    # Allows all headers.
)

certfile = 'localhost.pem'
keyfile = 'localhost-key.pem'

# Store connected clients
connected_clients = set()

#model = YOLO(f'best.pt')
model = YOLO(f'8_wapes_best_model.pt')
class_names = {
    0: "Blume-E-Ciggirate",
    1: "Diamond-E-Ciggirate",
    2: "ELFBAR-E-Ciggirate",
    3: "GEEK-E-Ciggirate",
    4: "Golden-E-Ciggirate",
    5: "Swift-E-Ciggirate",
    6: "Vuse-E-Ciggirate"
}

# Models for the API
class LoginRequest(BaseModel):
    email: str
    password: str


class SignupRequest(BaseModel):
    email: str
    password: str
    name: Optional[str] = None

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    session_id: Optional[str] = None

class Citation(BaseModel):
    document_uri: Optional[str] = None
    snippet: Optional[str] = None
    preview_url: Optional[str] = None

class ChatResponse(BaseModel):
    answer: str
    session_id: str
    citations: List[Citation] = []

# --- Quit-support tools (quit plan + craving tracker) ---
class QuitPlanRequest(BaseModel):
    quit_date: str  # ISO date, e.g. "2026-09-13"
    baseline_per_day: float = Field(ge=0, le=200)
    cost_per_unit: float = Field(ge=0, le=500)

class QuitPlanResponse(BaseModel):
    has_plan: bool
    quit_date: Optional[str] = None
    baseline_per_day: Optional[float] = None
    cost_per_unit: Optional[float] = None
    days_quit: Optional[int] = None
    estimated_avoided: Optional[float] = None
    estimated_saved: Optional[float] = None

class CravingLogRequest(BaseModel):
    trigger_label: Optional[str] = Field(default=None, max_length=100)
    intensity: Optional[int] = Field(default=None, ge=1, le=5)
    location: Optional[str] = Field(default=None, max_length=100)
    sos_used: bool = False

class CravingLogEntry(BaseModel):
    id: int
    trigger_label: Optional[str] = None
    intensity: Optional[int] = None
    location: Optional[str] = None
    sos_used: bool
    created_at: str

class CravingListResponse(BaseModel):
    entries: List[CravingLogEntry]
    total_count: int
    top_trigger: Optional[str] = None

# Utility functions
def verify_password(plain_password, hashed_password):
    return pwd_context.verify(plain_password, hashed_password)

def get_password_hash(password):
    return pwd_context.hash(password)

def create_token(user_id: int) -> str:
    payload = {
        "sub": str(user_id),
        "exp": datetime.now(timezone.utc) + timedelta(hours=JWT_EXPIRE_HOURS),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGO)

def require_auth(request: Request) -> int:
    token = request.cookies.get("token")
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGO])
        return int(payload["sub"])
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid or expired token")

def presign_s3(s3_uri: str) -> Optional[str]:
    if not s3_uri or not s3_uri.startswith("s3://"):
        return None
    bucket, _, key = s3_uri[5:].partition("/")
    if not bucket or not key:
        return None
    try:
        return s3_client.generate_presigned_url(
            "get_object",
            Params={"Bucket": bucket, "Key": key},
            ExpiresIn=3600,
        )
    except Exception:
        logger.exception("presign failed for %s", s3_uri)
        return None

def init_quit_tools_tables():
    """Additive-only setup for the quit plan / craving tracker feature.
    Uses IF NOT EXISTS everywhere so it's safe to run on every startup and
    never touches existing tables (users, etc.)."""
    cursor = conn.cursor()
    try:
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS quit_plans (
                user_id INTEGER PRIMARY KEY REFERENCES users(user_id) ON DELETE CASCADE,
                quit_date DATE NOT NULL,
                baseline_per_day NUMERIC(6,2) NOT NULL DEFAULT 0,
                cost_per_unit NUMERIC(8,2) NOT NULL DEFAULT 0,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS craving_logs (
                id SERIAL PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                trigger_label TEXT,
                intensity SMALLINT CHECK (intensity BETWEEN 1 AND 5),
                location TEXT,
                sos_used BOOLEAN NOT NULL DEFAULT false,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_craving_logs_user_created
            ON craving_logs (user_id, created_at DESC)
        """)
        conn.commit()
    except psycopg2.Error:
        conn.rollback()
        logger.exception("Failed to initialize quit-tools tables")

init_quit_tools_tables()

@app.websocket("/api/video")
async def video_stream(websocket: WebSocket):
    print('WebSocket is wating for the connection' )
    await websocket.accept()
    connected_clients.add(websocket)
    print('WebSocket connection established:', websocket.client)

    try:
        while True:
            message = await websocket.receive_bytes()  # Receive the WebSocket message as bytes
            if message.startswith(b'\xff\xd8'):  # JPEG start marker
                # This appears to be a valid JPEG image
                frame = cv2.imdecode(np.frombuffer(message, np.uint8), cv2.IMREAD_COLOR)

                results = model([frame])
                for result in results:
                    boxes = result.boxes  # Boxes object for bounding box outputs
                if len(boxes)>0:
                    boxxyn = boxes.xyxyn[0].tolist()  # Assuming this is the format you choose
                    conf = float(boxes.conf[0])
                    cls = int(boxes.cls[0])
                    className = class_names.get(cls, "Unknown Class")

                    if conf >= 0.80:
                        print(boxes[0])
                        print(className)
                        box_data = {"boundingbox": boxxyn,
                        "className":className}
                        print(box_data)
                        await websocket.send_text(json.dumps(box_data))
                    else:
                        await websocket.send_text("None")
                else:
                    await websocket.send_text("None")
            else:
                print('Received invalid image data: Not a JPEG image')
                continue
    except WebSocketDisconnect:
        pass
    finally:
        connected_clients.remove(websocket)


@app.get("/")
async def get_root():
    file_path = os.path.join(os.path.dirname(__file__), "index.html")
    return FileResponse(file_path)


@app.post("/login")
async def login(request: LoginRequest, response: Response):
    cursor = conn.cursor()
    cursor.execute(
        sql.SQL("SELECT user_id, password_hash FROM users WHERE email = %s"),
        [request.email]
    )
    user = cursor.fetchone()

    if user and verify_password(request.password, user[1]):
        token = create_token(user[0])
        response.set_cookie(
            key="token",
            value=token,
            httponly=True,
            secure=True,          # you serve HTTPS via localhost.pem
            samesite="lax",
            max_age=JWT_EXPIRE_HOURS * 3600,
            path="/",
        )
        return {"message": "Login successful", "user_id": user[0]}
    else:
        raise HTTPException(status_code=401, detail="Invalid credentials")

@app.post("/logout")
async def logout(response: Response):
    response.delete_cookie("token", path="/")
    return {"message": "Logged out"}

@app.post("/signup")
async def signup(request: SignupRequest):
    cursor = conn.cursor()

    # Hash the user's password before storing it
    hashed_password = get_password_hash(request.password)

    try:
        cursor.execute(
            sql.SQL("INSERT INTO users (name, email, password_hash) VALUES (%s, %s, %s) RETURNING user_id"),
            [request.name, request.email, hashed_password]
        )
        user_id = cursor.fetchone()[0]
        conn.commit()
        return {"message": "Signup successful", "user_id": user_id}
    except psycopg2.Error as e:
        conn.rollback()
        raise HTTPException(status_code=400, detail=str(e))

# @app.post("/upload")
# async def upload_files(files: List[UploadFile] = File(...)):
#     upload_dir = "/home/cs/Downloads/imagesc"
#     os.makedirs(upload_dir, exist_ok=True)

#     for file in files:
#         file_location = os.path.join(upload_dir, file.filename)
#         with open(file_location, "wb+") as file_object:
#             file_object.write(file.file.read())
#         print(file_location)
#     return {"info": f"{len(files)} file(s) uploaded successfully"}

@app.post("/upload")
def upload_files(files: List[UploadFile] = File(...),user_id: int = Depends(require_auth)):
    uploaded_files = []

    for file in files:
        # Validate file extension
        extension = file.filename.split(".")[-1].lower()
        if extension not in ALLOWED_EXTENSIONS:
            raise HTTPException(status_code=400, detail=f"File type .{extension} is not allowed.")

        try:
            s3_client.upload_fileobj(
                file.file,
                S3_BUCKET_NAME,
                file.filename
            )
            uploaded_files.append(file.filename)
            print(f"File {file.filename} uploaded successfully to S3 bucket {S3_BUCKET_NAME}.")
        except (NoCredentialsError, PartialCredentialsError):
            raise HTTPException(status_code=400, detail="AWS credentials are missing or invalid.")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to upload {file.filename}: {str(e)}")
        finally:
            file.file.close()  # Ensure the file is closed after upload

    return {
        "info": f"{len(uploaded_files)} file(s) uploaded successfully to S3.",
        "uploaded_files": uploaded_files
    }

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest,user_id: int = Depends(require_auth)):
    """RAG chatbot powered by Bedrock Knowledge Base."""
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")
    kwargs = {
        "input": {"text": req.message},
        "retrieveAndGenerateConfiguration": {
            "type": "KNOWLEDGE_BASE",
            "knowledgeBaseConfiguration": {
                "knowledgeBaseId": BEDROCK_KB_ID,
                "modelArn": BEDROCK_MODEL_ARN,
            },
        },
    }
    if req.session_id:
        kwargs["sessionId"] = req.session_id

    try:
        response = bedrock_agent_runtime.retrieve_and_generate(**kwargs)
    except Exception:
        logger.exception("Bedrock retrieve_and_generate failed")
        raise HTTPException(status_code=502, detail="Chat service is temporarily unavailable")

    # Flatten citations from Bedrock's nested structure
    citations: List[Citation] = []
    for cit in response.get("citations", []):
        for ref in cit.get("retrievedReferences", []):
            citations.append(Citation(
                document_uri=ref.get("location", {}).get("s3Location", {}).get("uri"),
                snippet=(ref.get("content", {}).get("text") or "")[:300],
                preview_url=presign_s3(ref.get("location", {}).get("s3Location", {}).get("uri"))
            ))

    return ChatResponse(
        answer=response["output"]["text"],
        session_id=response["sessionId"],
        citations=citations,
    )

def _compute_quit_plan_response(user_id: int) -> QuitPlanResponse:
    cursor = conn.cursor()
    cursor.execute(
        sql.SQL("SELECT quit_date, baseline_per_day, cost_per_unit FROM quit_plans WHERE user_id = %s"),
        [user_id],
    )
    row = cursor.fetchone()
    if not row:
        return QuitPlanResponse(has_plan=False)

    quit_date_val, baseline_per_day, cost_per_unit = row
    days_quit = max(0, (date.today() - quit_date_val).days)
    baseline_per_day = float(baseline_per_day)
    cost_per_unit = float(cost_per_unit)
    estimated_avoided = round(baseline_per_day * days_quit, 2)
    estimated_saved = round(estimated_avoided * cost_per_unit, 2)

    return QuitPlanResponse(
        has_plan=True,
        quit_date=quit_date_val.isoformat(),
        baseline_per_day=baseline_per_day,
        cost_per_unit=cost_per_unit,
        days_quit=days_quit,
        estimated_avoided=estimated_avoided,
        estimated_saved=estimated_saved,
    )

@app.get("/quit-plan", response_model=QuitPlanResponse)
def get_quit_plan(user_id: int = Depends(require_auth)):
    return _compute_quit_plan_response(user_id)

@app.post("/quit-plan", response_model=QuitPlanResponse)
def save_quit_plan(req: QuitPlanRequest, user_id: int = Depends(require_auth)):
    try:
        quit_date_val = date.fromisoformat(req.quit_date)
    except ValueError:
        raise HTTPException(status_code=400, detail="quit_date must be an ISO date (YYYY-MM-DD)")

    cursor = conn.cursor()
    try:
        cursor.execute(
            sql.SQL("""
                INSERT INTO quit_plans (user_id, quit_date, baseline_per_day, cost_per_unit, updated_at)
                VALUES (%s, %s, %s, %s, now())
                ON CONFLICT (user_id) DO UPDATE
                SET quit_date = EXCLUDED.quit_date,
                    baseline_per_day = EXCLUDED.baseline_per_day,
                    cost_per_unit = EXCLUDED.cost_per_unit,
                    updated_at = now()
            """),
            [user_id, quit_date_val, req.baseline_per_day, req.cost_per_unit],
        )
        conn.commit()
    except psycopg2.Error as e:
        conn.rollback()
        raise HTTPException(status_code=400, detail=str(e))

    return _compute_quit_plan_response(user_id)

@app.get("/cravings", response_model=CravingListResponse)
def list_cravings(user_id: int = Depends(require_auth), limit: int = 20):
    limit = max(1, min(limit, 100))
    cursor = conn.cursor()

    cursor.execute(
        sql.SQL("""
            SELECT id, trigger_label, intensity, location, sos_used, created_at
            FROM craving_logs
            WHERE user_id = %s
            ORDER BY created_at DESC
            LIMIT %s
        """),
        [user_id, limit],
    )
    entries = [
        CravingLogEntry(
            id=r[0],
            trigger_label=r[1],
            intensity=r[2],
            location=r[3],
            sos_used=r[4],
            created_at=r[5].isoformat(),
        )
        for r in cursor.fetchall()
    ]

    cursor.execute(
        sql.SQL("SELECT COUNT(*) FROM craving_logs WHERE user_id = %s"),
        [user_id],
    )
    total_count = cursor.fetchone()[0]

    cursor.execute(
        sql.SQL("""
            SELECT trigger_label, COUNT(*) AS c
            FROM craving_logs
            WHERE user_id = %s AND trigger_label IS NOT NULL
            GROUP BY trigger_label
            ORDER BY c DESC
            LIMIT 1
        """),
        [user_id],
    )
    top = cursor.fetchone()

    return CravingListResponse(
        entries=entries,
        total_count=total_count,
        top_trigger=top[0] if top else None,
    )

@app.post("/cravings", response_model=CravingLogEntry)
def log_craving(req: CravingLogRequest, user_id: int = Depends(require_auth)):
    cursor = conn.cursor()
    try:
        cursor.execute(
            sql.SQL("""
                INSERT INTO craving_logs (user_id, trigger_label, intensity, location, sos_used)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id, trigger_label, intensity, location, sos_used, created_at
            """),
            [user_id, req.trigger_label, req.intensity, req.location, req.sos_used],
        )
        row = cursor.fetchone()
        conn.commit()
    except psycopg2.Error as e:
        conn.rollback()
        raise HTTPException(status_code=400, detail=str(e))

    return CravingLogEntry(
        id=row[0],
        trigger_label=row[1],
        intensity=row[2],
        location=row[3],
        sos_used=row[4],
        created_at=row[5].isoformat(),
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=4000, ssl_keyfile=keyfile, ssl_certfile=certfile, ws_ping_interval=25)
