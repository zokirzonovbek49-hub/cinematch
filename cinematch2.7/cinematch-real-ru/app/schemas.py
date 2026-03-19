from __future__ import annotations

from typing import Any

from pydantic import BaseModel, EmailStr, Field


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=6, max_length=72)


class LoginRequest(RegisterRequest):
    pass


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class MovieOut(BaseModel):
    id: int
    tmdb_id: int
    title: str
    original_title: str | None = None
    overview: str | None = None
    genres: list[str] = []
    release_date: str | None = None
    release_year: int | None = None
    poster_url: str | None = None
    vote_average: float | None = None
    popularity: float | None = None

    @classmethod
    def from_model(cls, movie: Any) -> "MovieOut":
        return cls(
            id=movie.id,
            tmdb_id=movie.tmdb_id,
            title=movie.title,
            original_title=movie.original_title,
            overview=movie.overview,
            genres=list(movie.genres or []),
            release_date=movie.release_date,
            release_year=movie.release_year,
            poster_url=movie.poster_url,
            vote_average=movie.vote_average,
            popularity=movie.popularity,
        )


class FavoriteOut(BaseModel):
    id: int
    rank: int | None = None
    movie: MovieOut


class RecommendationOut(BaseModel):
    movie: MovieOut
    score: float
    matched_favorite: str | None = None
    shared_genres: list[str] = []
    key_themes: list[str] = []
    reason: str
    explanation_chips: list[str] = []


class FeedbackRequest(BaseModel):
    movie_id: int
    liked: bool
    rating: int | None = Field(default=None, ge=1, le=10)


class SetupRequest(BaseModel):
    tmdb_api_key: str = Field(min_length=10)
    pages: int = Field(default=6, ge=3, le=20)
