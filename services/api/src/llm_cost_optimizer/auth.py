from pwdlib import PasswordHash
from dotenv import load_dotenv
from datetime import datetime, timedelta, timezone
import os
import jwt
from jwt.exceptions import InvalidTokenError
from pydantic import BaseModel
load_dotenv()

class Token(BaseModel):
    access_token: str
    token_type: str
    
    
def create_access_token(data: dict, expires_delta: timedelta | None = None):
    to_encode = data.copy()
    if expires_data:
        expire = datetime.now(timezone.utc) + expire_delta
    else:
        expire = datetime.now(timezone.utc) + timedelta(minutes=15)
        
    to_encode.update({"exp": expire})
    return jwt.encode(
        to_encode,
        os.getenv("SECRET_KEY"),
        algorithm=os.getenv("ALGORITHM")
    )
        

password_hash = PasswordHash.recommended()

def verify_password(plain_password: str, hashed_password):
    return password_hash.verify(plain_password, hashed_password)

def get_hashed_password(plain_password: str):
    return password_hash.hash(plain_password)


