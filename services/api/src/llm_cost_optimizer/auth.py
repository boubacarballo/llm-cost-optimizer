from pwdlib import PasswordHash
from dotenv import load_dotenv
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import jwt
from jwt.exceptions import InvalidTokenError
from pydantic import BaseModel

# services/api/.env, explicit so it doesn't depend on cwd
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

class Token(BaseModel):
    access_token: str
    token_type: str
    
    
def create_access_token(data: dict, expires_delta: timedelta | None = None):
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.now(timezone.utc) + expires_delta
    else:
        expire = datetime.now(timezone.utc) + timedelta(minutes=15)
        
    to_encode.update({"exp": expire})
    return jwt.encode(
        to_encode,
        os.getenv("SECRET_KEY"),
        algorithm=os.getenv("ALGORITHM")
    )
def decode_jwt(token: str):
    return jwt.decode(
        token,
        os.getenv("SECRET_KEY"),
        algorithms=[os.getenv("ALGORITHM")]
    )
        

password_hash = PasswordHash.recommended()

def verify_password(plain_password: str, hashed_password):
    return password_hash.verify(plain_password, hashed_password)

def get_hashed_password(plain_password: str):
    return password_hash.hash(plain_password)


