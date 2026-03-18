"""
database.py — SQLAlchemy модели и утилиты для работы с SQLite.
Хранит: сделки (Trade), точки кривой капитала (EquityPoint).
"""

from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime, Boolean
from sqlalchemy.orm import declarative_base, sessionmaker
from datetime import datetime
import logging

logger = logging.getLogger(__name__)
Base = declarative_base()


class Trade(Base):
    """Запись о сделке (открытие + закрытие позиции)."""
    __tablename__ = "trades"

    id            = Column(Integer, primary_key=True, index=True)
    symbol        = Column(String, nullable=False)
    entry_time    = Column(DateTime)
    entry_price   = Column(Float)
    exit_time     = Column(DateTime, nullable=True)
    exit_price    = Column(Float, nullable=True)
    units         = Column(Float)               # Количество единиц актива
    pnl           = Column(Float, nullable=True)     # Прибыль/убыток в USD
    pnl_pct       = Column(Float, nullable=True)     # Прибыль/убыток в %
    exit_reason   = Column(String, nullable=True)    # "signal" | "stop_loss" | "take_profit" | "end_of_data"
    balance_after = Column(Float, nullable=True)
    is_backtest   = Column(Boolean, default=False)
    session_id    = Column(String, nullable=True)
    created_at    = Column(DateTime, default=datetime.utcnow)


class EquityPoint(Base):
    """Точка кривой капитала во времени."""
    __tablename__ = "equity_curve"

    id          = Column(Integer, primary_key=True, index=True)
    timestamp   = Column(DateTime)
    equity      = Column(Float)
    session_id  = Column(String, nullable=True)
    is_backtest = Column(Boolean, default=False)
    created_at  = Column(DateTime, default=datetime.utcnow)


def create_db(db_path: str = "trading.db"):
    """Инициализирует базу данных и возвращает (engine, SessionLocal)."""
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False}
    )
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    logger.info(f"Database initialized: {db_path}")
    return engine, SessionLocal
