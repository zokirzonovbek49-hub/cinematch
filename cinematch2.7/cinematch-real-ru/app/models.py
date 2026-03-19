from __future__ import annotations

from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)


class User(Base, TimestampMixin):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)

    favorites: Mapped[list[FavoriteMovie]] = relationship(back_populates="user", cascade="all, delete-orphan")
    interactions: Mapped[list[UserInteraction]] = relationship(back_populates="user", cascade="all, delete-orphan")
    watch_plans: Mapped[list[WatchPlan]] = relationship(back_populates="user", cascade="all, delete-orphan")
    recommendation_sessions: Mapped[list[RecommendationSession]] = relationship(back_populates="user", cascade="all, delete-orphan")


class Movie(Base, TimestampMixin):
    __tablename__ = "movies"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    tmdb_id: Mapped[int] = mapped_column(Integer, unique=True, index=True, nullable=False)
    title: Mapped[str] = mapped_column(String(255), index=True, nullable=False)
    original_title: Mapped[str | None] = mapped_column(String(255), nullable=True)
    overview: Mapped[str | None] = mapped_column(Text, nullable=True)
    genres: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    release_date: Mapped[str | None] = mapped_column(String(20), nullable=True)
    release_year: Mapped[int | None] = mapped_column(Integer, nullable=True)
    original_language: Mapped[str | None] = mapped_column(String(10), nullable=True)
    poster_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    vote_average: Mapped[float | None] = mapped_column(Float, nullable=True)
    popularity: Mapped[float | None] = mapped_column(Float, nullable=True)
    embedding: Mapped[list[float] | None] = mapped_column(JSON, nullable=True)
    source: Mapped[str] = mapped_column(String(32), default="tmdb", nullable=False)

    favorites: Mapped[list[FavoriteMovie]] = relationship(back_populates="movie")
    interactions: Mapped[list[UserInteraction]] = relationship(back_populates="movie")
    watch_plans: Mapped[list[WatchPlan]] = relationship(back_populates="movie")
    recommendation_entries: Mapped[list[RecommendationEntry]] = relationship(back_populates="movie")


class FavoriteMovie(Base, TimestampMixin):
    __tablename__ = "favorite_movies"
    __table_args__ = (UniqueConstraint("user_id", "movie_id", name="uq_user_favorite_movie"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    movie_id: Mapped[int] = mapped_column(ForeignKey("movies.id", ondelete="CASCADE"), nullable=False)
    rank: Mapped[int | None] = mapped_column(Integer, nullable=True)

    user: Mapped[User] = relationship(back_populates="favorites")
    movie: Mapped[Movie] = relationship(back_populates="favorites")


class UserInteraction(Base, TimestampMixin):
    __tablename__ = "user_interactions"
    __table_args__ = (UniqueConstraint("user_id", "movie_id", name="uq_user_interaction_movie"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    movie_id: Mapped[int] = mapped_column(ForeignKey("movies.id", ondelete="CASCADE"), nullable=False)
    liked: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    rating: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    hidden_from_recommendations: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    source_context: Mapped[str | None] = mapped_column(String(32), nullable=True)

    user: Mapped[User] = relationship(back_populates="interactions")
    movie: Mapped[Movie] = relationship(back_populates="interactions")


class WatchPlan(Base, TimestampMixin):
    __tablename__ = "watch_plans"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    movie_id: Mapped[int] = mapped_column(ForeignKey("movies.id", ondelete="CASCADE"), nullable=False, index=True)
    scheduled_for: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    remind_before_minutes: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    repeat_rule: Mapped[str] = mapped_column(String(16), default="none", nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    notified_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    last_trigger_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    user: Mapped[User] = relationship(back_populates="watch_plans")
    movie: Mapped[Movie] = relationship(back_populates="watch_plans")


class RecommendationSession(Base):
    __tablename__ = "recommendation_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    filters_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    generated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False, index=True)

    user: Mapped[User] = relationship(back_populates="recommendation_sessions")
    entries: Mapped[list[RecommendationEntry]] = relationship(back_populates="session", cascade="all, delete-orphan")


class RecommendationEntry(Base):
    __tablename__ = "recommendation_entries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("recommendation_sessions.id", ondelete="CASCADE"), nullable=False, index=True)
    movie_id: Mapped[int] = mapped_column(ForeignKey("movies.id", ondelete="CASCADE"), nullable=False, index=True)
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    matched_favorite_title: Mapped[str | None] = mapped_column(String(255), nullable=True)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    shared_genres: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    key_themes: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)

    session: Mapped[RecommendationSession] = relationship(back_populates="entries")
    movie: Mapped[Movie] = relationship(back_populates="recommendation_entries")


class AppSetting(Base, TimestampMixin):
    __tablename__ = "app_settings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    key: Mapped[str] = mapped_column(String(100), unique=True, index=True, nullable=False)
    value: Mapped[str] = mapped_column(Text, nullable=False)
