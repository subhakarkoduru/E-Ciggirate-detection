from fastapi import FastAPI, WebSocket, HTTPException, UploadFile, File, Request
from fastapi.responses import FileResponse
import cv2
import numpy as np
import os
import json
import logging
import datetime
from threading import Lock
from collections import defaultdict
from contextlib import contextmanager
from typing import List, Optional

from starlette.websockets import WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from passlib.context import CryptContext
import psycopg2
from psycopg2 import sql
from psycopg2 import pool as pg_pool
import boto3
from botocore.config import Config as BotoConfig
from botocore.config import Config
from botocore.exceptions import NoCredentialsError, PartialCredentialsError, ClientError
from ultralytics import YOLO

# ---- rate limiting (slowapi) ----
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger = logging.getLogger("chat")
logging.basicConfig(level=logging.INFO)

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# ---------------------------------------------------------------------------
# Database connection POOL (thread-safe; replaces single shared connection)
# ---------------------------------------------------------------------------
db_pool = pg_pool.ThreadedConnectionPool(
    minconn=1,
    maxconn=10,
    dbname="logindb",
    user="postgres",
    password=os.environ.get("DB_PASSWORD", "123456"),  # move secret to env in prod
    host="localhost",
    port="5432",
)


@contextmanager
def get_db_cursor(commit: bool = False):
    """Borrow a connection from the pool, yield a cursor, return it cleanly."""
    conn = db_pool.getconn()
    try:
        cursor = conn.cursor()
        yield cursor
        if commit:
            conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        cursor.close()
        db_pool.putconn(conn)


# ---------------------------------------------------------------------------
# COST GUARDRAIL 1: global daily Bedrock call cap (hard ceiling across ALL users)
# ---------------------------------------------------------------------------
class DailyBudget:
    """In-process daily counter. Resets at midnight (server local date).
    Best-effort only: resets on process restart and is per-worker."""

    def __init__(self, max_calls_per_day: int):
        self.max = max_calls_per_day
        self.count = 0
        self.day = datetime.date.today()
        self.lock = Lock()

    def allow(self) -> bool:
        with self.lock:
            today = datetime.date.today()
            if today != self.day:
                self.day = today
                self.count = 0
            if self.count >= self.max:
                return False
            self.count += 1
            return True


bedrock_budget = DailyBudget(max_calls_per_day=200)  # hard ceiling ~ $8/day on Sonnet

# ---------------------------------------------------------------------------
# COST GUARDRAIL 2: per-session daily message cap (stops one user spamming)
# ---------------------------------------------------------------------------
MAX_MSGS_PER_SESSION = 50
_session_counts = defaultdict(int)
_session_day = datetime.date.today()
_session_lock = Lock()


def allow_session(session_id: Optional[str]) -> bool:
    """Returns True if this session is still under its daily message cap.
    Unknown/None sessions (first message of a conversation) are always allowed."""
    if not session_id:
        return True
    global _session_day
    with _session_lock:
        today = datetime.date.today()
        if today != _session_day:
            _session_day = today
            _session_counts.clear()
        if _session_counts[session_id] >= MAX_MSGS_PER_SESSION:
            return False
        _session_counts[session_id] += 1
        return True


# ---------------------------------------------------------------------------
# Rate limiter (per-IP frequency limiting)
#
# Behind nginx, request.client.host is always 127.0.0.1, so we read the real
# client IP from X-Forwarded-For. Only trust the header when the request
# actually arrived via local nginx; otherwise fall back to the socket IP.
# ---------------------------------------------------------------------------
TRUSTED_PROXIES = {"127.0.0.1", "::1"}


def client_ip_key(request: Request) -> str:
    peer = request.client.host if request.client else None
    if peer in TRUSTED_PROXIES:
        xff = request.headers.get("x-forwarded-for")
        if xff:
            # first entry is the original client; nginx appends downstream hops
            return xff.split(",")[0].strip()
    return get_remote_address(request)


limiter = Limiter(key_func=client_ip_key)

app = FastAPI()
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# ---------------------------------------------------------------------------
# S3 config
# ---------------------------------------------------------------------------
S3_BUCKET_NAME = "eciggirate-detection"
S3_REGION = "us-east-1"
ALLOWED_EXTENSIONS = {"txt", "pdf", "png", "jpg", "jpeg", "gif"}

s3_client = boto3.client("s3", region_name=S3_REGION,config=Config(signature_version="s3v4"))

# ---------------------------------------------------------------------------
# Bedrock config WITH timeouts + retries (boto3 default is too long for a
# single-worker app shared with YOLO + WebSocket)
# ---------------------------------------------------------------------------
BEDROCK_KB_ID = os.environ["BEDROCK_KB_ID"]
BEDROCK_MODEL_ARN = os.environ["BEDROCK_MODEL_ARN"]
BEDROCK_REGION = os.environ.get("BEDROCK_REGION", "us-east-1")

boto_cfg = BotoConfig(
    connect_timeout=5,
    read_timeout=30,
    retries={"max_attempts": 2, "mode": "standard"},
)
bedrock_agent_runtime = boto3.client(
    "bedrock-agent-runtime", region_name=BEDROCK_REGION, config=boto_cfg
)

# ---------------------------------------------------------------------------
# CORS
# ---------------------------------------------------------------------------
origins = ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

certfile = "localhost.pem"
keyfile = "localhost-key.pem"

connected_clients = set()
model = YOLO("8_wapes_best_model.pt")
class_names = {
    0: "Blume-E-Ciggirate", 1: "Diamond-E-Ciggirate", 2: "ELFBAR-E-Ciggirate",
    3: "GEEK-E-Ciggirate", 4: "Golden-E-Ciggirate", 5: "Swift-E-Ciggirate",
    6: "Vuse-E-Ciggirate",
}


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def verify_password(plain, hashed):
    return pwd_context.verify(plain, hashed)


def get_password_hash(password):
    return pwd_context.hash(password)


def presign_s3(s3_uri: Optional[str]) -> Optional[str]:
    if not s3_uri or not s3_uri.startswith("s3://"):
        return None
    bucket, _, key = s3_uri[5:].partition("/")
    if not bucket or not key:
        return None
    try:
        return s3_client.generate_presigned_url(
            "get_object", Params={"Bucket": bucket, "Key": key}, ExpiresIn=3600
        )
    except Exception:
        logger.exception("presign failed for %s", s3_uri)
        return None


# ---------------------------------------------------------------------------
# WebSocket video stream (unchanged behaviour)
# ---------------------------------------------------------------------------
@app.websocket("/api/video")
async def video_stream(websocket: WebSocket):
    await websocket.accept()
    connected_clients.add(websocket)
    try:
        while True:
            message = await websocket.receive_bytes()
            if message.startswith(b"\xff\xd8"):  # JPEG start marker
                frame = cv2.imdecode(np.frombuffer(message, np.uint8), cv2.IMREAD_COLOR)
                results = model([frame])
                boxes = None
                for result in results:
                    boxes = result.boxes
                if boxes is not None and len(boxes) > 0:
                    boxxyn = boxes.xyxyn[0].tolist()
                    conf = float(boxes.conf[0])
                    cls = int(boxes.cls[0])
                    className = class_names.get(cls, "Unknown Class")
                    if conf >= 0.80:
                        await websocket.send_text(json.dumps(
                            {"boundingbox": boxxyn, "className": className}))
                    else:
                        await websocket.send_text("None")
                else:
                    await websocket.send_text("None")
            else:
                continue
    except WebSocketDisconnect:
        pass
    finally:
        connected_clients.discard(websocket)


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------
@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/")
async def get_root():
    return FileResponse(os.path.join(os.path.dirname(__file__), "index.html"))


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------
@app.post("/login")
@limiter.limit("10/minute")
async def login(request: Request, body: LoginRequest):
    with get_db_cursor() as cursor:
        cursor.execute(
            sql.SQL("SELECT user_id, password_hash FROM users WHERE email = %s"),
            [body.email],
        )
        user = cursor.fetchone()
    if user and verify_password(body.password, user[1]):
        return {"message": "Login successful", "user_id": user[0]}
    raise HTTPException(status_code=401, detail="Invalid credentials")


@app.post("/signup")
@limiter.limit("5/minute")
async def signup(request: Request, body: SignupRequest):
    hashed = get_password_hash(body.password)
    try:
        with get_db_cursor(commit=True) as cursor:
            cursor.execute(
                sql.SQL("INSERT INTO users (name, email, password_hash) "
                        "VALUES (%s, %s, %s) RETURNING user_id"),
                [body.name, body.email, hashed],
            )
            user_id = cursor.fetchone()[0]
        return {"message": "Signup successful", "user_id": user_id}
    except psycopg2.Error as e:
        raise HTTPException(status_code=400, detail=str(e))


# ---------------------------------------------------------------------------
# Upload
# ---------------------------------------------------------------------------
@app.post("/upload")
@limiter.limit("20/minute")
def upload_files(request: Request, files: List[UploadFile] = File(...)):
    uploaded_files = []
    for file in files:
        extension = file.filename.split(".")[-1].lower()
        if extension not in ALLOWED_EXTENSIONS:
            raise HTTPException(status_code=400, detail=f"File type .{extension} is not allowed.")
        try:
            s3_client.upload_fileobj(file.file, S3_BUCKET_NAME, file.filename)
            uploaded_files.append(file.filename)
        except (NoCredentialsError, PartialCredentialsError):
            raise HTTPException(status_code=400, detail="AWS credentials are missing or invalid.")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to upload {file.filename}: {e}")
        finally:
            file.file.close()
    return {"info": f"{len(uploaded_files)} file(s) uploaded successfully to S3.",
            "uploaded_files": uploaded_files}


# ---------------------------------------------------------------------------
# Chat (RAG via Bedrock Knowledge Base)
# ---------------------------------------------------------------------------
def _invoke_bedrock(message: str, session_id: Optional[str]):
    kwargs = {
        "input": {"text": message},
        "retrieveAndGenerateConfiguration": {
            "type": "KNOWLEDGE_BASE",
            "knowledgeBaseConfiguration": {
                "knowledgeBaseId": BEDROCK_KB_ID,
                "modelArn": BEDROCK_MODEL_ARN,
                # COST GUARDRAIL 3: cap output tokens (the expensive side)
                "generationConfiguration": {
                    "inferenceConfig": {
                        "textInferenceConfig": {
                            "maxTokens": 512,
                            "temperature": 0.3,
                        }
                    }
                },
            },
        },
    }
    if session_id:
        kwargs["sessionId"] = session_id
    return bedrock_agent_runtime.retrieve_and_generate(**kwargs)


# Phrases the model emits on a spurious low-confidence refusal. Kept short and
# matched only against SHORT answers, so a real answer that happens to contain
# one of these words is not falsely treated as a refusal.
REFUSAL_MARKERS = (
    "unable to assist",
    "sorry, i am unable",
    "i cannot help",
    "i can't help",
    "i'm unable to help",
)


def _looks_like_refusal(text: str) -> bool:
    t = (text or "").strip().lower()
    return len(t) < 200 and any(m in t for m in REFUSAL_MARKERS)


@app.post("/chat", response_model=ChatResponse)
@limiter.limit("15/minute")
def chat(request: Request, req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    # COST GUARDRAIL 2: per-session message cap
    if not allow_session(req.session_id):
        raise HTTPException(
            status_code=429,
            detail="You've reached the message limit for this session. Please start a new chat.",
        )

    # COST GUARDRAIL 1: global daily call cap
    if not bedrock_budget.allow():
        raise HTTPException(
            status_code=503,
            detail="The assistant has reached today's usage limit. Please try again tomorrow.",
        )

    try:
        response = _invoke_bedrock(req.message, req.session_id)
    except ClientError as e:
        code = e.response.get("Error", {}).get("Code", "")
        # SESSION FIX: stale/invalid session -> retry once with a fresh session
        if req.session_id and code in (
            "ValidationException", "ResourceNotFoundException", "ConflictException"
        ):
            logger.warning("Stale/conflicting session %s (%s); retrying fresh",
                           req.session_id, code)
            try:
                response = _invoke_bedrock(req.message, None)
            except Exception:
                logger.exception("Bedrock retry failed")
                raise HTTPException(status_code=502,
                                    detail="Chat service is temporarily unavailable")
        else:
            logger.exception("Bedrock retrieve_and_generate failed (%s)", code)
            raise HTTPException(status_code=502,
                                detail="Chat service is temporarily unavailable")
    except Exception:
        logger.exception("Bedrock retrieve_and_generate failed")
        raise HTTPException(status_code=502,
                            detail="Chat service is temporarily unavailable")

    # SPURIOUS REFUSAL FIX: the model sometimes returns a short refusal on one
    # pass and a real answer on the next (the "send it twice and it works"
    # behaviour). Retry once automatically so the user never has to resend.
    answer_text = response["output"]["text"]
    if _looks_like_refusal(answer_text):
        logger.warning("Spurious refusal detected; retrying once. session=%s",
                       req.session_id)
        try:
            retry_session = response.get("sessionId") or req.session_id
            response = _invoke_bedrock(req.message, retry_session)
            answer_text = response["output"]["text"]
        except Exception:
            logger.exception("Refusal-retry failed; returning original response")

    citations: List[Citation] = []
    for cit in response.get("citations", []):
        for ref in cit.get("retrievedReferences", []):
            uri = ref.get("location", {}).get("s3Location", {}).get("uri")
            citations.append(Citation(
                document_uri=uri,
                snippet=(ref.get("content", {}).get("text") or "")[:300],
                preview_url=presign_s3(uri),
            ))

    return ChatResponse(
        answer=answer_text,
        session_id=response["sessionId"],
        citations=citations,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=4000,
                ssl_keyfile=keyfile, ssl_certfile=certfile, ws_ping_interval=25)