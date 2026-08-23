import os
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv
from fastapi import Depends
from sqlalchemy.orm import sessionmaker
from sqlmodel import Session, create_engine

# explicit, so the URL resolves the same way regardless of cwd
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

engine = create_engine(
    os.getenv("DATABASE_URL"),
    echo=True,
    pool_pre_ping=True,
)

SessionLocal = sessionmaker(bind=engine, class_=Session, expire_on_commit=False)


def get_session():
    with SessionLocal() as session:
        yield session


SessionDep = Annotated[Session, Depends(get_session)]
