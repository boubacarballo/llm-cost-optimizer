from llm_cost_optimizer.chat import Chat, Response
from llm_cost_optimizer.utils import TaskType, load_models_configs, breakdown_results, get_candidate_models, select_model_and_provider, compute_request_cost, hash_text, get_model
import os
from pathlib import Path
from fastapi import FastAPI, Depends, HTTPException
from fastapi.responses import (
    JSONResponse,
)
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from contextlib import asynccontextmanager
from pydantic import BaseModel
from typing import Literal, Annotated
import time
from datetime import datetime, timedelta
import uvicorn
from llm_cost_optimizer.database import SessionDep
from llm_cost_optimizer.models import RequestEvent, RoutingFailure, User, APIKey
from llm_cost_optimizer.types.types import RoutingContext
from llm_cost_optimizer.verification import verify
from llm_cost_optimizer.auth import get_hashed_password, verify_password, create_access_token, Token, decode_jwt, generate_api_key
from arq.connections import RedisSettings
from sqlmodel import select
from arq import create_pool
import httpx
from dotenv import load_dotenv
from fastapi.responses import StreamingResponse
from jwt.exceptions import InvalidTokenError
from llm_cost_optimizer.auth import (
    api_key_scheme,
    handle_api_key
)


# services/api/.env, explicit so it doesn't depend on cwd
load_dotenv(Path(__file__).resolve().parents[2] / ".env")


oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")



class Users(BaseModel):
    email: str
    name: str | None = None
    
class UserSignupData(BaseModel):
    email: str
    password: str
    
def get_user(session: SessionDep, username: str):
    user = session.exec(select(User).where(User.email == username)).first()
    if not user:
        return None
    return user
    
# Not a real user's hash -- verified against on every "no such user" login so
# that path costs the same as a real password check and can't be timed to
# enumerate valid emails.
_DUMMY_PASSWORD_HASH = get_hashed_password("dummy-password-for-timing-safety")

def authenticate_user(session: SessionDep, username: str, password: str):
    user = get_user(session, username)
    if not user:
        verify_password(password, _DUMMY_PASSWORD_HASH)
        return False
    if not verify_password(password, user.password_hash):
        return False

    return user

async def get_current_user(token: Annotated[str, Depends(oauth2_scheme)], session: SessionDep):
    credentials_exception = HTTPException(
        status_code=401,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = decode_jwt(token)
        username = payload.get('sub')
        if not username:
            raise credentials_exception
        user = get_user(session, username)
        if not user:
            raise credentials_exception
        return Users(
            email=user.email,
            name=user.name
        )
    except InvalidTokenError:
        raise credentials_exception
        
    

@asynccontextmanager
async def lifespan(app: FastAPI):
    
    global redis
    global async_client
    async_client = httpx.AsyncClient()
    redis = await create_pool(RedisSettings())
    global prompt_classifier_url
    global task_classifier_url
    global model_configs_path
    task_classifier_url = os.getenv("TASK_CLASSIFIER_SERVER_URL")
    prompt_classifier_url = os.getenv("PROMPT_CLASSIFIER_SERVER_URL")
    model_configs_path = os.getenv("MODEL_CONFIGS_PATH")
    global config
    config = load_models_configs(model_configs_path)
    
    if not prompt_classifier_url:
        raise RuntimeError("Unable to get prompt classifier URL")
        
    if not model_configs_path:
        raise RuntimeError("Unable to load model configurations")
    
    global chat
    chat = Chat()
    
    yield
    
app = FastAPI(lifespan=lifespan)

@app.get("/")
async def home():
    return {"message": "Hello world"}


@app.get("/test")
async def test(token: Annotated[str, Depends(oauth2_scheme)]):
    return {"message": "test passed"}

class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str
class ChatRequest(BaseModel):
    messages: list[Message]
    
@app.post("/token")
async def login(form_data: Annotated[OAuth2PasswordRequestForm, Depends()], session: SessionDep) -> Token:
    user = authenticate_user(session, form_data.username, form_data.password)
    if not user:
        raise HTTPException(
            status_code=400,
            detail="Incorrect username or password, please try again"
        )
    access_token_expires = timedelta(minutes=int(os.getenv("ACCESS_TOKEN_EXPIRES_MINUTES", "15")))
    access_token = create_access_token(
        data={"sub": user.email},
        expires_delta=access_token_expires,
    )
    return Token(
        access_token=access_token,
        token_type="bearer"
    )
    
@app.post("/signup")
async def signup(user: UserSignupData, session: SessionDep):
    existing_user = get_user(session, user.email)
    if existing_user:
        raise HTTPException(
            status_code=400,
            detail="User already exist, please login or use different email"
        )
    new_user = User(
        email=user.email,
        password_hash=get_hashed_password(user.password)
    )
    session.add(new_user)
    session.commit()
    session.refresh(new_user)
    return Users(email=new_user.email, name=new_user.name)
    
    
@app.get("/users/me")
async def read_users_me(current_user: Annotated[Users, Depends(get_current_user)], session: SessionDep):

    return current_user

@app.post("/api")
async def generate_api_key_endpoint(
    user: Annotated[Users, Depends(get_current_user)],
    db: SessionDep
):
    user_info = get_user(
        db,
        user.email
    )
    api_key = await generate_api_key(user_info, db)

    return JSONResponse(
        content={"api-key": api_key},
        status_code=201
    )
    
    

    

@app.post("/chat")
async def chat(req: ChatRequest, session: SessionDep, api_key: Annotated[str, Depends(handle_api_key)]):

    prompt_text = req.messages[-1].content
    # rough char/4 estimate, reused for both the classifier call and the routing context
    token_count = int(len(prompt_text) // 4)
    context_provided = True if len(req.messages) else False

    params = {
        "prompt": prompt_text,
    }
    response = await async_client.post(
        url=task_classifier_url,
        json=params
    )
    result = response.json()
    print("Got request back from task classifier")
    task_type = TaskType(result["task_type_1"][0])
    res = await async_client.post(
        url=prompt_classifier_url,
        json={
            "prompt": str(prompt_text),
            "token_count": token_count,
            "context_window": token_count,
            "context_provided": context_provided,
            "task_type": task_type.value,
            "device": "auto"
        }
    )
    data = res.json()
    print("Got response back from prompt classifier")
    model_config = get_model(
        data=data,
        context_window=120000
    )
    model_response = await chat.send_request(
        messages=req.messages,
        model_config=model_config
    )
    
    model_response.cost = compute_request_cost(model_config, model_response.input_tokens, model_response.output_tokens)
    request_event = RequestEvent(
            prompt_hash=hash_text(prompt_text),
            model=model_config["id"],
            provider=model_config["provider"],
            cost=model_response.cost,
            latency=0.0, 
            escalated=False,
    )
    
    session.add(request_event)
    session.commit()
    session.refresh(request_event)

    # everything the verification worker needs to make a routing failure interpretable
    routing_context = RoutingContext(
        prompt=prompt_text,
        token_count=token_count,
        context_provided=context_provided,
        context_window=token_count,
        task_type=task_type,
        task_tier=int(data["results"]["tier"]),
    )
    await redis.enqueue_job('handle_verification', task_type, prompt_text, model_response.output_text, model_config, routing_context)

    return {
        "output_text": model_response.output_text,
        "input_tokens": model_response.input_tokens,
        "output_tokens": model_response.output_tokens,
        "latency": model_response.latency,
        "cost": model_response.cost,
        "model_id": model_response.model_id,
        "prompt_classification": data,
    }
    
def start():
    uvicorn.run("llm_cost_optimizer.main:app", host="127.0.0.1", port=8080, reload=True)
    
    
    
