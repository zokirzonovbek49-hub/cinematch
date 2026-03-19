from __future__ import annotations

import re
from difflib import SequenceMatcher
from sqlalchemy import select
from sqlalchemy.orm import Session

from .models import Movie

_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "for", "part", "chapter",
    "фильм", "и", "или", "на", "в", "по", "часть", "глава",
}


def normalize_text(value: str | None) -> str:
    if not value:
        return ""
    text = value.casefold()
    replacements = {
        "ё": "е",
        "–": "-",
        "—": "-",
        "&": " and ",
        "/": " ",
        "\\": " ",
        ":": " ",
        ";": " ",
        ",": " ",
        ".": " ",
        "!": " ",
        "?": " ",
        "(": " ",
        ")": " ",
        "[": " ",
        "]": " ",
        "{": " ",
        "}": " ",
        "'": "",
        '"': " ",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(value: str | None) -> list[str]:
    text = normalize_text(value)
    if not text:
        return []
    return [token for token in text.split() if token and token not in _STOPWORDS]


def _joined_genres(movie: Movie) -> str:
    return " ".join(movie.genres or [])


def _joined_search_blob(movie: Movie) -> str:
    return " ".join([
        movie.title or "",
        movie.original_title or "",
        _joined_genres(movie),
        movie.overview or "",
        str(movie.release_year or ""),
    ])


def score_movie(movie: Movie, query: str) -> float:
    query_norm = normalize_text(query)
    if not query_norm:
        return 0.0

    query_tokens = tokenize(query_norm)
    title = normalize_text(movie.title)
    original = normalize_text(movie.original_title)
    overview = normalize_text(movie.overview)
    genres = normalize_text(_joined_genres(movie))
    year = str(movie.release_year or "")

    title_tokens = set(tokenize(title))
    original_tokens = set(tokenize(original))
    overview_tokens = set(tokenize(overview))
    genre_tokens = set(tokenize(genres))

    score = 0.0

    exact_targets = {title, original}
    if query_norm in exact_targets:
        score += 2000
    if any(target.startswith(query_norm) for target in exact_targets if target):
        score += 1200
    if any(query_norm in target for target in exact_targets if target):
        score += 850

    token_overlap_title = len(set(query_tokens) & (title_tokens | original_tokens))
    token_overlap_meta = len(set(query_tokens) & (overview_tokens | genre_tokens))
    score += token_overlap_title * 180
    score += token_overlap_meta * 55

    if year and year in query_norm:
        score += 150

    # Reward ordered token presence inside title/original title.
    if query_tokens:
        ordered = " ".join(query_tokens)
        if ordered and ordered in title:
            score += 260
        if ordered and ordered in original:
            score += 220

    # Fuzzy similarity for typos and close spellings.
    title_ratio = SequenceMatcher(None, query_norm, title).ratio() if title else 0.0
    original_ratio = SequenceMatcher(None, query_norm, original).ratio() if original else 0.0
    token_ratios = [SequenceMatcher(None, query_norm, token).ratio() for token in title_tokens | original_tokens]
    best_token_ratio = max(token_ratios) if token_ratios else 0.0
    score += max(title_ratio, original_ratio) * 350
    score += best_token_ratio * 240

    # Popularity / rating as soft tie-breakers.
    score += min(float(movie.popularity or 0.0), 500.0) * 0.10
    score += float(movie.vote_average or 0.0) * 3.0

    return score


def search_movies_local(db: Session, query: str, limit: int = 20, threshold: float = 120.0) -> list[Movie]:
    query = (query or "").strip()
    if not query:
        return db.scalars(select(Movie).order_by(Movie.popularity.desc().nullslast(), Movie.vote_average.desc().nullslast()).limit(limit)).all()

    movies = db.scalars(select(Movie)).all()
    scored: list[tuple[float, Movie]] = []
    for movie in movies:
        score = score_movie(movie, query)
        if score >= threshold:
            scored.append((score, movie))
    scored.sort(key=lambda item: (item[0], float(item[1].popularity or 0.0), float(item[1].vote_average or 0.0)), reverse=True)

    unique: list[Movie] = []
    seen: set[int] = set()
    for _, movie in scored:
        if movie.id in seen:
            continue
        seen.add(movie.id)
        unique.append(movie)
        if len(unique) >= limit:
            break
    return unique
