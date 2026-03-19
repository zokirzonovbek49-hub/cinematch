from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import httpx
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .config import get_settings
from .models import AppSetting, Movie

settings = get_settings()

TMDB_BASE_URL = "https://api.themoviedb.org/3"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"

CURATED_POPULAR_TITLES = [
    "Avengers: Endgame",
    "Avengers: Infinity War",
    "Spider-Man: No Way Home",
    "The Batman",
    "Black Panther",
    "Black Panther: Wakanda Forever",
    "Doctor Strange in the Multiverse of Madness",
    "Thor: Ragnarok",
    "Captain Marvel",
    "Guardians of the Galaxy Vol. 3",
    "Furious 7",
    "The Fate of the Furious",
    "Fast X",
    "John Wick",
    "John Wick: Chapter 4",
    "Mission: Impossible – Fallout",
    "Mission: Impossible – Dead Reckoning Part One",
    "Top Gun: Maverick",
    "Mad Max: Fury Road",
    "Tenet",
    "Dune",
    "Dune: Part Two",
    "Avatar: The Way of Water",
    "Interstellar",
    "Ready Player One",
    "Fantastic Beasts and Where to Find Them",
    "Fantastic Beasts: The Secrets of Dumbledore",
    "The Hunger Games: The Ballad of Songbirds & Snakes",
    "The Matrix Resurrections",
    "Alita: Battle Angel",
    "Oppenheimer",
    "Joker",
    "Bohemian Rhapsody",
    "The Revenant",
    "Parasite",
    "La La Land",
    "1917",
    "Ford v Ferrari",
    "The Wolf of Wall Street",
    "A Star Is Born",
    "Deadpool",
    "Deadpool 2",
    "Jumanji: Welcome to the Jungle",
    "Jumanji: The Next Level",
    "Minions",
    "The Super Mario Bros. Movie",
    "Paddington 2",
    "Central Intelligence",
    "The Hangover Part III",
    "Free Guy",
    "Barbie",
    "The Lion King",
    "Frozen II",
    "Zootopia",
    "Coco",
    "Inside Out",
    "Toy Story 4",
    "Soul",
    "Encanto",
    "Turning Red",
    "It",
    "It Chapter Two",
    "A Quiet Place",
    "A Quiet Place Part II",
    "Get Out",
    "Us",
    "The Conjuring 2",
    "Annabelle Comes Home",
    "Smile",
    "M3GAN",
    "Knives Out",
    "Glass Onion: A Knives Out Mystery",
    "The Gentlemen",
    "Bullet Train",
    "Now You See Me 2",
    "Ocean's 8",
    "The Equalizer",
    "The Meg",
    "Meg 2: The Trench",
    "Uncharted",
    "Creed",
    "Creed III",
    "Venom",
    "Venom: Let There Be Carnage",
    "Shazam!",
    "Shazam! Fury of the Gods",
    "Aquaman",
    "Aquaman and the Lost Kingdom",
    "Wonder Woman",
    "Wonder Woman 1984",
    "No Time to Die",
    "Skyfall",
    "The Gray Man",
    "Extraction",
    "Extraction 2",
    "Edge of Tomorrow",
    "Oblivion",
    "The Maze Runner",
    "Divergent",
    "The Greatest Showman",
]


def get_tmdb_key(db: Session | None = None) -> str | None:
    if settings.tmdb_api_key:
        return settings.tmdb_api_key
    if db is None:
        return None
    setting = db.scalar(select(AppSetting).where(AppSetting.key == "tmdb_api_key"))
    return setting.value if setting else None


def build_poster_url(file_path: str | None) -> str | None:
    if not file_path:
        return None
    return f"{TMDB_IMAGE_BASE}{file_path}"


def normalize_title(value: str) -> str:
    return (
        value.lower()
        .replace("–", "-")
        .replace("—", "-")
        .replace(":", "")
        .replace("'", "")
        .replace("’", "")
        .replace("!", "")
        .replace("?", "")
        .replace("  ", " ")
        .strip()
    )


class TMDBClient:
    def __init__(self, api_key: str, language: str | None = None):
        self.api_key = api_key
        self.language = language or settings.default_language

    async def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = params or {}
        params["api_key"] = self.api_key
        params.setdefault("language", self.language)
        async with httpx.AsyncClient(base_url=TMDB_BASE_URL, timeout=30.0) as client:
            response = await client.get(path, params=params)
            response.raise_for_status()
            return response.json()

    async def fetch_genres(self) -> dict[int, str]:
        payload = await self._get("/genre/movie/list")
        return {genre["id"]: genre["name"] for genre in payload.get("genres", [])}

    async def discover_movies(self, page: int = 1, sort_by: str = "popularity.desc") -> list[dict[str, Any]]:
        payload = await self._get(
            "/discover/movie",
            params={
                "page": page,
                "include_adult": False,
                "include_video": False,
                "sort_by": sort_by,
                "vote_count.gte": 100,
            },
        )
        return payload.get("results", [])

    async def search_movies(self, query: str, page: int = 1) -> list[dict[str, Any]]:
        payload = await self._get(
            "/search/movie",
            params={"query": query, "page": page, "include_adult": False},
        )
        return payload.get("results", [])


async def upsert_tmdb_movies(
    db: Session,
    items: Iterable[dict[str, Any]],
    genre_map: dict[int, str],
) -> list[Movie]:
    movies: list[Movie] = []
    for item in items:
        tmdb_id = item.get("id")
        title = item.get("title")
        if not tmdb_id or not title:
            continue

        movie = db.scalar(select(Movie).where(Movie.tmdb_id == tmdb_id))
        genres = [genre_map[g] for g in item.get("genre_ids", []) if g in genre_map]
        release_date = item.get("release_date") or None
        release_year = None
        if release_date and len(release_date) >= 4 and release_date[:4].isdigit():
            release_year = int(release_date[:4])

        payload = {
            "title": title,
            "original_title": item.get("original_title"),
            "overview": item.get("overview") or None,
            "genres": genres,
            "release_date": release_date,
            "release_year": release_year,
            "original_language": item.get("original_language"),
            "poster_url": build_poster_url(item.get("poster_path")),
            "vote_average": item.get("vote_average"),
            "popularity": item.get("popularity"),
            "source": "tmdb",
        }

        if movie is None:
            movie = Movie(tmdb_id=tmdb_id, **payload)
            db.add(movie)
        else:
            for key, value in payload.items():
                setattr(movie, key, value)
        movies.append(movie)

    db.commit()
    for movie in movies:
        db.refresh(movie)
    return movies


def get_curated_movies_from_db(db: Session) -> list[Movie]:
    movies = db.scalars(select(Movie).where(Movie.embedding.is_not(None), Movie.source == "tmdb")).all()
    by_norm: dict[str, Movie] = {}
    for movie in movies:
        for candidate in [movie.title, movie.original_title]:
            if candidate:
                by_norm.setdefault(normalize_title(candidate), movie)
    ordered: list[Movie] = []
    for title in CURATED_POPULAR_TITLES:
        movie = by_norm.get(normalize_title(title))
        if movie is not None:
            ordered.append(movie)
    return ordered


async def ensure_curated_movies(db: Session, client: TMDBClient, genre_map: dict[int, str]) -> int:
    existing = get_curated_movies_from_db(db)
    existing_norms = {normalize_title(m.original_title or m.title) for m in existing}
    added = 0
    for title in CURATED_POPULAR_TITLES:
        norm = normalize_title(title)
        if norm in existing_norms:
            continue
        items = await client.search_movies(title, page=1)
        if not items:
            continue
        best = None
        for item in items:
            item_titles = [item.get("title") or "", item.get("original_title") or ""]
            item_norms = {normalize_title(x) for x in item_titles if x}
            if norm in item_norms:
                best = item
                break
        if best is None:
            best = items[0]
        await upsert_tmdb_movies(db, [best], genre_map)
        existing_norms.add(norm)
        added += 1
    return added
