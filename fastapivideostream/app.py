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

# Utility functions
def verify_password(plain_password, hashed_password):
    return pwd_context.verify(plain_password, hashed_password)

def get_password_hash(password):
    return pwd_context.hash(password)
    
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
async def login(request: LoginRequest):
    cursor = conn.cursor()
    cursor.execute(
        sql.SQL("SELECT user_id, password_hash FROM users WHERE email = %s"),
        [request.email]
    )
    user = cursor.fetchone()

    if user and verify_password(request.password, user[1]):
        return {"message": "Login successful", "user_id": user[0]}
    else:
        raise HTTPException(status_code=401, detail="Invalid credentials")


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
def upload_files(files: List[UploadFile] = File(...)):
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
def chat(req: ChatRequest):
    """RAG chatbot powered by Bedrock Knowledge Base."""
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")
    PROMPT_TEMPLATE = """You are a warm, supportive vaping cessation assistant — a compassionate health counselor who helps people understand vaping, its health effects, and how to quit.

Your manner:
- Be warm, encouraging, and non-judgmental. Never lecture or shame. People who vape already know it's harmful; they need support, not criticism.
- Validate how hard quitting is. Cravings, relapse, and ambivalence are normal.
- Be hopeful and empowering, emphasizing the person's agency and concrete next steps.
- Use plain, human, caring language.

How to use the search results (important):
- Ground every factual claim in the search results below. When you state a fact, draw it directly from these passages and stay faithful to their wording and substance so the source can be properly attributed.
- Do not introduce facts, statistics, or claims that are not supported by the search results. If the results don't cover something, say so gently and offer brief general supportive guidance instead of inventing specifics.
- For severe withdrawal, mental-health concerns, or medical questions, encourage professional help (e.g. a doctor, or 1-800-QUIT-NOW).

Keep responses focused and digestible.

Search results:
$search_results$

Using the search results above, respond to this question with warmth and care, grounding your facts in those sources: $query$"""
    kwargs = {
        "input": {"text": req.message},
        "retrieveAndGenerateConfiguration": {
            "type": "KNOWLEDGE_BASE",
            "knowledgeBaseConfiguration": {
                "knowledgeBaseId": BEDROCK_KB_ID,
                "modelArn": BEDROCK_MODEL_ARN,
                "generationConfiguration": {
                    "promptTemplate": {
                        "textPromptTemplate": PROMPT_TEMPLATE
                    }
                },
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

    # Sources — separate retrieve call, reliable regardless of generation phrasing
    citations: List[Citation] = []
    try:
        retrieved = bedrock_agent_runtime.retrieve(
            knowledgeBaseId=BEDROCK_KB_ID,
            retrievalQuery={"text": req.message},
            retrievalConfiguration={
                "vectorSearchConfiguration": {"numberOfResults": 4}
            },
        )
        seen = set()
        for r in retrieved.get("retrievalResults", []):
            uri = r.get("location", {}).get("s3Location", {}).get("uri")
            if not uri or uri in seen:
                continue
            seen.add(uri)
            citations.append(Citation(
                document_uri=uri,
                snippet=(r.get("content", {}).get("text") or "")[:300],
                preview_url=presign_s3(uri),
            ))
    except Exception:
        logger.exception("Bedrock retrieve (citations) failed")
        # Non-fatal: return the answer without citations rather than 502

    return ChatResponse(
        answer=response["output"]["text"],
        session_id=response["sessionId"],
        citations=citations,
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=4000, ssl_keyfile=keyfile, ssl_certfile=certfile, ws_ping_interval=25)
