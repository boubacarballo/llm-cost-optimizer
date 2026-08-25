from pwdlib import PasswordHash
from dotenv import load_dotenv
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import jwt
from jwt.exceptions import InvalidTokenError
from pydantic import BaseModel
from llm_cost_optimizer.models import APIKey, User
import secrets
from sqlmodel import select
from fastapi.exceptions import HTTPException
from fastapi.security import (
    APIKeyHeader,
    APIKeyCookie
)
from fastapi import (
    Security,
)
import hashlib
from typing import Annotated
from fastapi import Depends
from llm_cost_optimizer.database import SessionDep

api_key_scheme = APIKeyHeader(name='x-api-key')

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



################### API key related utilities

def generate_api_key_hashes():
    plaintext = secrets.token_urlsafe(32)
    key_hash = hashlib.sha256(plaintext.encode()).hexdigest()
    return plaintext, key_hash


def hash_api_key(api_key):
    return hashlib.sha256(api_key.encode()).hexdigest()

async def generate_api_key(user, db):
    api_key, api_key_hash = generate_api_key_hashes()
    new_api_key = APIKey(
        user_id=user.id,
        api_key_hash=api_key_hash,
    )
    
    db.add(new_api_key)
    db.commit()
    db.refresh(new_api_key)
    
    return api_key


async def handle_api_key(api_key: Annotated[str, Depends(api_key_scheme)], db: SessionDep):
    
    hashed_key = hash_api_key(api_key)
    
    key = db.exec(
        select(APIKey).where(APIKey.api_key_hash == hashed_key)
    ).first()
    
    if not key:
        return HTTPException(
            status_code=402,
            detail="Invalid API Key"
        )
        
    if not key.active:
        return HTTPException(
            status_code=401,
            detail="The API Key is not currently active. Please create a new api key"
        )
        
    return api_key
        
    




