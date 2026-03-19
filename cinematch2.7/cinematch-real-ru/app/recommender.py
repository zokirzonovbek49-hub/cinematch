from __future__ import annotations

import re
from collections import Counter
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from .config import get_settings
from .models import FavoriteMovie, Movie, UserInteraction

settings = get_settings()

STOPWORDS = {
    "и", "в", "во", "на", "с", "со", "по", "из", "за", "для", "к", "ко", "о", "об", "что", "это",
    "не", "но", "а", "как", "или", "от", "до", "под", "над", "его", "ее", "их", "the", "of", "and",
    "to", "in", "a", "an", "is", "are", "with", "from", "that", "this", "about", "into", "through",
}
STATUS_WEIGHTS = {
    "want_watch": 0.14,
    "watching": 0.18,
    "watched": 0.10,
    "liked": 0.22,
    "disliked": -0.18,
    "hidden": -0.30,
}


class Recommender:
    def __init__(self) -> None:
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(settings.sentence_model_name)
        return self._model

    @staticmethod
    def movie_to_text(movie: Movie) -> str:
        genres = ", ".join(movie.genres or [])
        overview = movie.overview or ""
        original = f"Оригинальное название: {movie.original_title}." if movie.original_title and movie.original_title != movie.title else ""
        year = f"Год: {movie.release_year}." if movie.release_year else ""
        return f"Название: {movie.title}. {original} Жанры: {genres}. {year} Описание: {overview}".strip()

    def encode_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        embeddings = self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False, batch_size=32)
        return [embedding.tolist() for embedding in embeddings]

    def precompute_missing_embeddings(self, db: Session, progress: dict[str, Any] | None = None, limit: int | None = None) -> int:
        stmt = select(Movie).where(Movie.embedding.is_(None)).order_by(Movie.popularity.desc().nullslast())
        if limit:
            stmt = stmt.limit(limit)
        movies = db.scalars(stmt).all()
        if not movies:
            return 0
        texts = [self.movie_to_text(movie) for movie in movies]
        if progress is not None:
            progress.update({"stage": "embedding", "total": len(movies), "current": 0, "message": "Считаю эмбеддинги..."})
        embeddings = self.encode_texts(texts)
        for idx, (movie, embedding) in enumerate(zip(movies, embeddings), start=1):
            movie.embedding = embedding
            if progress is not None:
                progress.update({"current": idx, "message": f"Считаю эмбеддинги: {idx}/{len(movies)}"})
        db.commit()
        return len(movies)

    @staticmethod
    def _to_array(embedding: list[float] | None) -> np.ndarray | None:
        if not embedding:
            return None
        return np.asarray(embedding, dtype=np.float32)

    @staticmethod
    def _normalize(vector: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(vector))
        return vector if norm == 0 else vector / norm

    def _extract_keywords(self, text: str | None, limit: int = 3) -> list[str]:
        if not text:
            return []
        words = re.findall(r"[A-Za-zА-Яа-яЁё]{4,}", text.lower())
        filtered = [word for word in words if word not in STOPWORDS]
        return [word for word, _ in Counter(filtered).most_common(limit)]

    def _ensure_embeddings(self, db: Session, movies: list[Movie]) -> None:
        missing = [movie for movie in movies if movie and not movie.embedding]
        if not missing:
            return
        for movie, embedding in zip(missing, self.encode_texts([self.movie_to_text(movie) for movie in missing])):
            movie.embedding = embedding
        db.commit()

    def _interaction_weight(self, interaction: UserInteraction) -> float:
        base = STATUS_WEIGHTS.get(interaction.status or "", 0.0)
        if interaction.liked:
            base = max(base, 0.18)
        if interaction.rating:
            centered = (interaction.rating - 5.5) / 4.5
            base += centered * 0.12
        return base

    def _collect_profile(self, db: Session, user_id: int) -> dict[str, Any]:
        favorites = db.scalars(select(FavoriteMovie).where(FavoriteMovie.user_id == user_id).options(joinedload(FavoriteMovie.movie)).order_by(FavoriteMovie.rank.asc().nullslast(), FavoriteMovie.created_at.asc())).all()
        interactions = db.scalars(select(UserInteraction).where(UserInteraction.user_id == user_id).options(joinedload(UserInteraction.movie))).all()
        self._ensure_embeddings(db, [fav.movie for fav in favorites] + [it.movie for it in interactions if it.movie])

        favorite_movies: list[Movie] = []
        favorite_vectors: list[np.ndarray] = []
        favorite_weights: list[float] = []
        positive_vectors: list[np.ndarray] = []
        positive_weights: list[float] = []
        negative_vectors: list[np.ndarray] = []
        exclude_ids: set[int] = set()
        hidden_ids: set[int] = set()
        watched_ids: set[int] = set()
        status_counts: Counter[str] = Counter()

        for favorite in favorites:
            vector = self._to_array(favorite.movie.embedding)
            if vector is None:
                continue
            favorite_movies.append(favorite.movie)
            favorite_vectors.append(vector)
            rank = favorite.rank or len(favorite_vectors)
            favorite_weights.append(max(1.7 - 0.12 * (rank - 1), 1.0))
            exclude_ids.add(favorite.movie.id)

        for interaction in interactions:
            if not interaction.movie:
                continue
            exclude_ids.add(interaction.movie.id)
            status = interaction.status or ("liked" if interaction.liked else None)
            if status:
                status_counts[status] += 1
            if status == "hidden" or interaction.hidden_from_recommendations:
                hidden_ids.add(interaction.movie.id)
            if status == "watched":
                watched_ids.add(interaction.movie.id)
            vector = self._to_array(interaction.movie.embedding)
            if vector is None:
                continue
            weight = self._interaction_weight(interaction)
            if weight > 0:
                positive_vectors.append(vector)
                positive_weights.append(weight)
            elif weight < 0:
                negative_vectors.append(vector * abs(weight))

        if not favorite_vectors:
            raise ValueError("Сначала добавьте хотя бы 1 любимый фильм. Идеально — 5.")

        favorite_profile = np.average(np.stack(favorite_vectors), axis=0, weights=np.asarray(favorite_weights, dtype=np.float32))
        profile = favorite_profile.copy()
        if positive_vectors:
            positive_profile = np.average(np.stack(positive_vectors), axis=0, weights=np.asarray(positive_weights, dtype=np.float32))
            profile = 0.78 * favorite_profile + 0.22 * positive_profile
        if negative_vectors:
            negative_profile = np.mean(np.stack(negative_vectors), axis=0)
            profile = profile - 0.10 * negative_profile
        profile = self._normalize(profile)
        return {
            "favorites": favorites,
            "favorite_movies": favorite_movies,
            "favorite_vectors": favorite_vectors,
            "profile": profile,
            "exclude_ids": exclude_ids,
            "hidden_ids": hidden_ids,
            "watched_ids": watched_ids,
            "interactions": interactions,
            "status_counts": status_counts,
        }

    def _passes_filters(self, movie: Movie, filters: dict[str, Any] | None, watched_ids: set[int]) -> bool:
        if not filters:
            return True
        genre = (filters.get("genre") or "").strip()
        if genre and genre not in (movie.genres or []):
            return False
        year_from = filters.get("year_from")
        if year_from and (movie.release_year or 0) < int(year_from):
            return False
        year_to = filters.get("year_to")
        if year_to and (movie.release_year or 9999) > int(year_to):
            return False
        min_vote = filters.get("min_vote")
        if min_vote and float(movie.vote_average or 0.0) < float(min_vote):
            return False
        if filters.get("only_with_poster") and not movie.poster_url:
            return False
        if filters.get("exclude_watched") and movie.id in watched_ids:
            return False
        return True

    def _build_reason(self, movie: Movie, matched_favorite: Movie | None, profile_score: float, match_score: float) -> dict[str, Any]:
        key_themes = self._extract_keywords(movie.overview)
        shared_genres = sorted(set(movie.genres or []) & set(matched_favorite.genres or [])) if matched_favorite else []
        chips: list[str] = []
        parts: list[str] = []
        if matched_favorite:
            parts.append(f"Ближе всего к вашему любимому фильму «{matched_favorite.title}»." )
            chips.append(f"Похоже на {matched_favorite.title}")
        if shared_genres:
            parts.append(f"Совпадают жанры: {', '.join(shared_genres[:3])}.")
            chips.extend(shared_genres[:2])
        if key_themes:
            parts.append(f"Ключевые темы: {', '.join(key_themes)}.")
            chips.extend(key_themes[:2])
        parts.append(f"Близость к профилю: {profile_score:.3f}.")
        if matched_favorite:
            parts.append(f"Близость к якорному любимому фильму: {match_score:.3f}.")
        return {
            "matched_favorite": matched_favorite.title if matched_favorite else None,
            "shared_genres": shared_genres,
            "key_themes": key_themes,
            "reason": " ".join(parts),
            "explanation_chips": list(dict.fromkeys(chips))[:4],
        }

    def _candidate_movies(self, db: Session) -> list[Movie]:
        return db.scalars(select(Movie).where(Movie.embedding.is_not(None)).order_by(Movie.popularity.desc().nullslast())).all()

    def get_user_recommendations(self, db: Session, user_id: int, top_n: int = 20, filters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        profile_data = self._collect_profile(db, user_id)
        favorite_movies = profile_data["favorite_movies"]
        favorite_vectors = profile_data["favorite_vectors"]
        profile = profile_data["profile"]
        exclude_ids = profile_data["exclude_ids"]
        hidden_ids = profile_data["hidden_ids"]
        watched_ids = profile_data["watched_ids"]

        scored: list[tuple[Movie, float, float, Movie | None]] = []
        for movie in self._candidate_movies(db):
            if movie.id in exclude_ids or movie.id in hidden_ids:
                continue
            if not self._passes_filters(movie, filters, watched_ids):
                continue
            vector = self._to_array(movie.embedding)
            if vector is None:
                continue
            profile_score = float(np.dot(profile, vector))
            best_match = None
            best_match_score = -1.0
            for favorite_movie, favorite_vector in zip(favorite_movies, favorite_vectors):
                similarity = float(np.dot(favorite_vector, vector))
                if similarity > best_match_score:
                    best_match_score = similarity
                    best_match = favorite_movie
            final_score = 0.72 * profile_score + 0.28 * best_match_score + min(float(movie.vote_average or 0.0), 9.5) * 0.005
            scored.append((movie, final_score, best_match_score, best_match))

        scored.sort(key=lambda item: (item[1], float(item[0].vote_average or 0.0), float(item[0].popularity or 0.0)), reverse=True)
        recommendations: list[dict[str, Any]] = []
        seen_genres: Counter[str] = Counter()
        for movie, final_score, match_score, best_match in scored:
            if len(recommendations) >= top_n:
                break
            genres = movie.genres or []
            if genres:
                dominant = genres[0]
                if seen_genres[dominant] >= 4:
                    continue
                seen_genres[dominant] += 1
            explanation = self._build_reason(movie, best_match, final_score, match_score)
            recommendations.append({"movie": movie, "score": final_score, **explanation})
        return recommendations

    def get_similar_movies(self, db: Session, movie_id: int, top_n: int = 20, exclude_ids: set[int] | None = None) -> list[dict[str, Any]]:
        movie = db.get(Movie, movie_id)
        if not movie:
            raise ValueError("Фильм не найден")
        self._ensure_embeddings(db, [movie])
        source_vector = self._to_array(movie.embedding)
        if source_vector is None:
            raise ValueError("Для фильма пока нет эмбеддинга")
        exclude_ids = set(exclude_ids or set()) | {movie_id}
        items: list[tuple[Movie, float]] = []
        for candidate in self._candidate_movies(db):
            if candidate.id in exclude_ids:
                continue
            vector = self._to_array(candidate.embedding)
            if vector is None:
                continue
            items.append((candidate, float(np.dot(source_vector, vector))))
        items.sort(key=lambda item: (item[1], float(item[0].vote_average or 0.0), float(item[0].popularity or 0.0)), reverse=True)
        results: list[dict[str, Any]] = []
        for idx, (candidate, score) in enumerate(items[:top_n], start=1):
            explanation = self._build_reason(candidate, movie, score, score)
            explanation["reason"] = f"Похоже на «{movie.title}». {explanation['reason']}"
            results.append({"movie": candidate, "score": score, **explanation, "rank": idx})
        return results

    def build_taste_profile(self, db: Session, user_id: int) -> dict[str, Any]:
        profile_data = self._collect_profile(db, user_id)
        favorites = profile_data["favorites"]
        interactions = profile_data["interactions"]
        genre_counter: Counter[str] = Counter()
        years: list[int] = []
        franchise_counter: Counter[str] = Counter()
        for fav in favorites:
            for genre in fav.movie.genres or []:
                genre_counter[genre] += 2
            if fav.movie.release_year:
                years.append(fav.movie.release_year)
            root = (fav.movie.title or "").split(":")[0].split("-")[0].strip()
            if root:
                franchise_counter[root] += 1
        for interaction in interactions:
            if interaction.status in {"liked", "watching", "watched", "want_watch"} or interaction.liked:
                for genre in interaction.movie.genres or []:
                    genre_counter[genre] += 1
                if interaction.movie.release_year:
                    years.append(interaction.movie.release_year)
        dominant_genres = [genre for genre, _ in genre_counter.most_common(5)]
        avg_year = round(sum(years) / len(years)) if years else None
        mood_tags: list[str] = []
        if any(g in dominant_genres for g in ["Science Fiction", "Sci-Fi", "Fantasy"]):
            mood_tags.append("любит фантастические миры")
        if any(g in dominant_genres for g in ["Action", "Adventure"]):
            mood_tags.append("тяготеет к большому зрелищу")
        if any(g in dominant_genres for g in ["Drama", "Thriller"]):
            mood_tags.append("ценит напряжённые истории")
        if any(g in dominant_genres for g in ["Comedy", "Family", "Animation"]):
            mood_tags.append("любит лёгкие и семейные фильмы")
        if not mood_tags:
            mood_tags.append("смешанный и гибкий профиль вкуса")
        return {
            "favorites": favorites,
            "dominant_genres": dominant_genres,
            "avg_year": avg_year,
            "franchises": [name for name, _ in franchise_counter.most_common(4)],
            "status_counts": profile_data["status_counts"],
            "mood_tags": mood_tags,
        }


recommender = Recommender()
