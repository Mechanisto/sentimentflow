"""
Konfigurasi database SQLAlchemy untuk SentimentFlow Backend.
Mendukung SQLite di PVC (default untuk Kubernetes/Minikube) maupun PostgreSQL
melalui environment variable DATABASE_URL.
"""

import os
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import Column, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:////data/sentimentflow.db")

connect_args = {}
if DATABASE_URL.startswith("sqlite"):
    # Pastikan direktori file SQLite tersedia
    db_file = DATABASE_URL.replace("sqlite:///", "", 1)
    if db_file and db_file != ":memory:":
        Path(db_file).parent.mkdir(parents=True, exist_ok=True)
    connect_args = {"check_same_thread": False}

engine = create_engine(DATABASE_URL, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class ReviewAnalysis(Base):
    __tablename__ = "review_analyses"

    id = Column(Integer, primary_key=True, index=True)
    original_text = Column(Text, nullable=False)
    cleaned_text = Column(Text, nullable=False)
    sentiment = Column(String(20), index=True, nullable=False)
    score = Column(Float, nullable=False)
    category = Column(String(64), index=True, nullable=False, default="Umum")
    model_variant = Column(String(64), nullable=False)
    inference_time_ms = Column(Float, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), index=True)


def init_db() -> None:
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
