from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import func, inspect, select, text
from sqlalchemy.orm import Session, joinedload

from .auth import authenticate_user, create_access_token, decode_token, get_current_user, hash_password
from .config import get_settings
from .db import Base, SessionLocal, engine, get_db, session_scope
from .models import AppSetting, FavoriteMovie, Movie, RecommendationEntry, RecommendationSession, User, UserInteraction, WatchPlan
from .recommender import recommender
from .schemas import FeedbackRequest, LoginRequest, MovieOut, RecommendationOut, RegisterRequest, SetupRequest, TokenResponse
from .search import search_movies_local
from .tmdb import CURATED_POPULAR_TITLES, TMDBClient, ensure_curated_movies, get_curated_movies_from_db, get_tmdb_key, upsert_tmdb_movies

settings = get_settings()
BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
app = FastAPI(title=settings.app_name)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

STATUS_LABELS = {
    "liked": "Нравится",
    "want_watch": "Хочу посмотреть",
    "watching": "Смотрю",
    "watched": "Уже посмотрел",
    "disliked": "Не понравилось",
    "hidden": "Скрыто из рекомендаций",
}
REPEAT_LABELS = {"none": "Без повтора", "daily": "Каждый день", "weekly": "Каждую неделю"}


def render(request: Request, template: str, context: dict[str, Any], status_code: int = 200) -> HTMLResponse:
    context["request"] = request
    context["app_name"] = settings.app_name
    context.setdefault("current_user", request.state.current_user if hasattr(request.state, "current_user") else None)
    context.setdefault("status_labels", STATUS_LABELS)
    context.setdefault("repeat_labels", REPEAT_LABELS)
    return templates.TemplateResponse(template, context, status_code=status_code)


@app.middleware("http")
async def load_user(request: Request, call_next):
    request.state.current_user = None
    token = request.cookies.get("access_token")
    if token:
        try:
            payload = decode_token(token)
            email = payload.get("sub")
            if email:
                with SessionLocal() as db:
                    request.state.current_user = db.scalar(select(User).where(User.email == email))
        except Exception:
            request.state.current_user = None
    return await call_next(request)


def init_database() -> None:
    Base.metadata.create_all(bind=engine)
    apply_schema_updates()


def apply_schema_updates() -> None:
    inspector = inspect(engine)
    with engine.begin() as conn:
        if "user_interactions" in inspector.get_table_names():
            cols = {col["name"] for col in inspector.get_columns("user_interactions")}
            if "status" not in cols:
                conn.execute(text("ALTER TABLE user_interactions ADD COLUMN status VARCHAR(32)"))
            if "hidden_from_recommendations" not in cols:
                conn.execute(text("ALTER TABLE user_interactions ADD COLUMN hidden_from_recommendations BOOLEAN DEFAULT 0 NOT NULL"))
            if "source_context" not in cols:
                conn.execute(text("ALTER TABLE user_interactions ADD COLUMN source_context VARCHAR(32)"))
        if "watch_plans" in inspector.get_table_names():
            cols = {col["name"] for col in inspector.get_columns("watch_plans")}
            if "remind_before_minutes" not in cols:
                conn.execute(text("ALTER TABLE watch_plans ADD COLUMN remind_before_minutes INTEGER DEFAULT 0 NOT NULL"))
            if "repeat_rule" not in cols:
                conn.execute(text("ALTER TABLE watch_plans ADD COLUMN repeat_rule VARCHAR(16) DEFAULT 'none' NOT NULL"))
            if "last_trigger_at" not in cols:
                conn.execute(text("ALTER TABLE watch_plans ADD COLUMN last_trigger_at DATETIME"))
    Base.metadata.create_all(bind=engine)


async def bootstrap_movies_task(api_key: str, pages: int) -> None:
    app.state.bootstrap_status.update({"status": "running", "message": "Подключаюсь к TMDB...", "current": 0, "total": max(pages, 1), "stage": "download", "done": False, "error": None})
    try:
        client = TMDBClient(api_key)
        genre_map = await client.fetch_genres()
        with session_scope() as db:
            set_setting(db, "tmdb_api_key", api_key)
            for page in range(1, pages + 1):
                items = await client.discover_movies(page=page)
                await upsert_tmdb_movies(db, items, genre_map)
                app.state.bootstrap_status.update({"current": page, "total": pages, "message": f"Загружена страница {page} из {pages}.", "stage": "download"})
            app.state.bootstrap_status.update({"stage": "curated", "message": "Добавляю подборку 100 популярных фильмов...", "current": 0, "total": len(CURATED_POPULAR_TITLES)})
            added = await ensure_curated_movies(db, client, genre_map)
            app.state.bootstrap_status.update({"stage": "embedding", "message": f"Подборка готова. Новых фильмов: {added}. Считаю эмбеддинги..."})
            embedded = recommender.precompute_missing_embeddings(db, progress=app.state.bootstrap_status)
            app.state.bootstrap_status.update({"status": "done", "done": True, "message": f"Готово. Загружены реальные фильмы из TMDB, новые эмбеддинги: {embedded}."})
    except Exception as exc:
        app.state.bootstrap_status.update({"status": "error", "done": False, "error": str(exc), "message": f"Ошибка инициализации: {exc}"})


def get_setting(db: Session, key: str) -> str | None:
    item = db.scalar(select(AppSetting).where(AppSetting.key == key))
    return item.value if item else None


def set_setting(db: Session, key: str, value: str) -> None:
    item = db.scalar(select(AppSetting).where(AppSetting.key == key))
    if item is None:
        db.add(AppSetting(key=key, value=value))
    else:
        item.value = value
    db.commit()


def has_movies(db: Session) -> bool:
    return (db.scalar(select(func.count(Movie.id))) or 0) > 0


def bootstrap_status() -> dict[str, Any]:
    return app.state.bootstrap_status


async def ensure_curated_catalog_if_needed(db: Session) -> None:
    api_key = get_tmdb_key(db)
    if not api_key:
        return
    curated = get_curated_movies_from_db(db)
    if len(curated) >= min(len(CURATED_POPULAR_TITLES), 100):
        return
    client = TMDBClient(api_key)
    genre_map = await client.fetch_genres()
    await ensure_curated_movies(db, client, genre_map)
    recommender.precompute_missing_embeddings(db, limit=80)


@app.on_event("startup")
async def on_startup() -> None:
    init_database()
    app.state.bootstrap_status = {"status": "idle", "message": "", "current": 0, "total": 0, "stage": None, "done": False, "error": None}
    with SessionLocal() as db:
        effective_key = settings.tmdb_api_key or get_setting(db, "tmdb_api_key")
        if effective_key and not has_movies(db) and app.state.bootstrap_status["status"] == "idle":
            asyncio.create_task(bootstrap_movies_task(effective_key, settings.discover_pages))


def parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def parse_int(value: str | None) -> int | None:
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def current_filters(request: Request) -> dict[str, Any]:
    params = request.query_params
    min_vote = params.get("min_vote")
    return {
        "genre": (params.get("genre") or "").strip(),
        "year_from": parse_int(params.get("year_from")),
        "year_to": parse_int(params.get("year_to")),
        "min_vote": float(min_vote) if min_vote else None,
        "exclude_watched": parse_bool(params.get("exclude_watched"), True),
        "only_with_poster": parse_bool(params.get("only_with_poster"), False),
    }


def clean_filters(filters: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in filters.items() if value not in (None, "", False)}


def available_genres(db: Session) -> list[str]:
    genres: set[str] = set()
    for raw in db.scalars(select(Movie.genres)).all():
        genres.update(raw or [])
    return sorted(genres)


def get_or_create_interaction(db: Session, user_id: int, movie_id: int) -> UserInteraction:
    interaction = db.scalar(select(UserInteraction).where(UserInteraction.user_id == user_id, UserInteraction.movie_id == movie_id))
    if interaction is None:
        interaction = UserInteraction(user_id=user_id, movie_id=movie_id)
        db.add(interaction)
        db.flush()
    return interaction


def update_interaction_state(db: Session, user_id: int, movie_id: int, *, status: str | None = None, liked: bool | None = None, rating: int | None = None, hidden: bool | None = None, source_context: str | None = None) -> UserInteraction:
    interaction = get_or_create_interaction(db, user_id, movie_id)
    if status is not None:
        interaction.status = status
    if liked is not None:
        interaction.liked = liked
    if rating is not None:
        interaction.rating = rating
    if hidden is not None:
        interaction.hidden_from_recommendations = hidden
        if hidden and not interaction.status:
            interaction.status = "hidden"
    if source_context is not None:
        interaction.source_context = source_context
    db.commit()
    return interaction


def active_plans_for_user(db: Session, user_id: int) -> list[WatchPlan]:
    return db.scalars(select(WatchPlan).where(WatchPlan.user_id == user_id, WatchPlan.is_active.is_(True)).options(joinedload(WatchPlan.movie)).order_by(WatchPlan.scheduled_for.asc())).all()


def trigger_time(plan: WatchPlan) -> datetime:
    return plan.scheduled_for - timedelta(minutes=plan.remind_before_minutes or 0)


def split_watch_plans(plans: list[WatchPlan]) -> tuple[list[WatchPlan], list[WatchPlan]]:
    now = datetime.now()
    return [p for p in plans if trigger_time(p) <= now and p.is_active], [p for p in plans if trigger_time(p) > now and p.is_active]


def watch_plan_payload(plan: WatchPlan) -> dict[str, Any]:
    return {"id": plan.id, "movie_title": plan.movie.title, "movie_id": plan.movie_id, "scheduled_for": plan.scheduled_for.isoformat(), "trigger_at": trigger_time(plan).isoformat(), "repeat_rule": plan.repeat_rule, "remind_before_minutes": plan.remind_before_minutes}


def save_recommendation_session(db: Session, user_id: int, filters: dict[str, Any], recommendations: list[dict[str, Any]]) -> RecommendationSession:
    session = RecommendationSession(user_id=user_id, filters_json=clean_filters(filters) or None)
    db.add(session)
    db.flush()
    for idx, item in enumerate(recommendations, start=1):
        db.add(RecommendationEntry(session_id=session.id, movie_id=item["movie"].id, rank=idx, score=item["score"], matched_favorite_title=item.get("matched_favorite"), reason=item.get("reason"), shared_genres=item.get("shared_genres") or [], key_themes=item.get("key_themes") or []))
    db.commit()
    db.refresh(session)
    return session


def profile_stats_context(db: Session, user_id: int) -> dict[str, Any]:
    return recommender.build_taste_profile(db, user_id)


def library_groups(db: Session, user_id: int) -> dict[str, list[UserInteraction]]:
    interactions = db.scalars(select(UserInteraction).where(UserInteraction.user_id == user_id).options(joinedload(UserInteraction.movie)).order_by(UserInteraction.updated_at.desc(), UserInteraction.created_at.desc())).all()
    groups = {key: [] for key in ["liked", "want_watch", "watching", "watched", "hidden"]}
    for interaction in interactions:
        key = interaction.status or ("liked" if interaction.liked else None)
        if interaction.hidden_from_recommendations:
            key = "hidden"
        if key in groups:
            groups[key].append(interaction)
    return groups


@app.get("/api/health")
def api_health(db: Session = Depends(get_db)) -> dict[str, Any]:
    return {"status": "ok", "movies": db.scalar(select(func.count(Movie.id))), "users": db.scalar(select(func.count(User.id))), "bootstrap": bootstrap_status()}


@app.post("/api/setup/start")
async def api_setup_start(payload: SetupRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    if bootstrap_status()["status"] == "running":
        raise HTTPException(status_code=409, detail="Инициализация уже идёт")
    set_setting(db, "tmdb_api_key", payload.tmdb_api_key)
    asyncio.create_task(bootstrap_movies_task(payload.tmdb_api_key, payload.pages))
    return {"message": "Инициализация запущена", "status": bootstrap_status()}


@app.get("/api/setup/status")
def api_setup_status() -> dict[str, Any]:
    return bootstrap_status()


@app.post("/api/auth/register", response_model=TokenResponse)
def api_register(payload: RegisterRequest, db: Session = Depends(get_db)) -> TokenResponse:
    email = payload.email.lower().strip()
    if db.scalar(select(User).where(User.email == email)):
        raise HTTPException(status_code=409, detail="Пользователь с таким email уже существует")
    user = User(email=email, hashed_password=hash_password(payload.password))
    db.add(user)
    db.commit()
    return TokenResponse(access_token=create_access_token(user.email))


@app.post("/api/auth/login", response_model=TokenResponse)
def api_login(payload: LoginRequest, db: Session = Depends(get_db)) -> TokenResponse:
    user = authenticate_user(db, payload.email, payload.password)
    if not user:
        raise HTTPException(status_code=401, detail="Неверный email или пароль")
    return TokenResponse(access_token=create_access_token(user.email))


@app.get("/api/auth/me")
def api_me(current_user: User = Depends(get_current_user)) -> dict[str, Any]:
    return {"id": current_user.id, "email": current_user.email}


@app.get("/api/movies/search")
def api_movie_search(q: str = "", limit: int = 20, db: Session = Depends(get_db)) -> dict[str, Any]:
    return {"items": [MovieOut.from_model(movie).model_dump() for movie in search_movies_local(db, q, limit=limit)]}


@app.post("/api/feedback")
def api_feedback(payload: FeedbackRequest, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> dict[str, Any]:
    movie = db.get(Movie, payload.movie_id)
    if not movie:
        raise HTTPException(status_code=404, detail="Фильм не найден")
    status = "liked" if payload.liked else "disliked"
    update_interaction_state(db, current_user.id, payload.movie_id, status=status, liked=payload.liked, rating=payload.rating, hidden=False, source_context="api")
    return {"message": "Обратная связь сохранена"}


@app.get("/api/recommendations", response_model=list[RecommendationOut])
def api_recommendations(genre: str | None = None, year_from: int | None = None, year_to: int | None = None, min_vote: float | None = None, exclude_watched: bool = True, only_with_poster: bool = False, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> list[RecommendationOut]:
    filters = {"genre": genre or "", "year_from": year_from, "year_to": year_to, "min_vote": min_vote, "exclude_watched": exclude_watched, "only_with_poster": only_with_poster}
    recommendations = recommender.get_user_recommendations(db, current_user.id, top_n=20, filters=filters)
    return [RecommendationOut(movie=MovieOut.from_model(item["movie"]), score=item["score"], matched_favorite=item.get("matched_favorite"), shared_genres=item.get("shared_genres") or [], key_themes=item.get("key_themes") or [], reason=item.get("reason") or "", explanation_chips=item.get("explanation_chips") or []) for item in recommendations]


@app.get("/api/liked")
def api_liked_movies(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> dict[str, Any]:
    liked_items = library_groups(db, current_user.id)["liked"]
    plan_map = {plan.movie_id: plan for plan in active_plans_for_user(db, current_user.id)}
    return {"items": [{"status": item.status, "liked_at": item.updated_at.isoformat(), "rating": item.rating, "movie": MovieOut.from_model(item.movie).model_dump(), "watch_plan": watch_plan_payload(plan_map[item.movie_id]) if item.movie_id in plan_map else None} for item in liked_items]}


@app.get("/", response_class=HTMLResponse)
def page_home(request: Request, db: Session = Depends(get_db)) -> HTMLResponse:
    if not has_movies(db):
        return render(request, "setup.html", {"status": bootstrap_status()})
    current_user = request.state.current_user
    movies = db.scalars(select(Movie).order_by(Movie.popularity.desc().nullslast()).limit(12)).all()
    favorites = []
    profile = None
    if current_user:
        favorites = db.scalars(select(FavoriteMovie).where(FavoriteMovie.user_id == current_user.id).options(joinedload(FavoriteMovie.movie)).order_by(FavoriteMovie.rank.asc())).all()
        if favorites:
            profile = profile_stats_context(db, current_user.id)
    return render(request, "index.html", {"movies": movies, "favorites": favorites, "profile": profile})


@app.get("/search", response_class=HTMLResponse)
def page_search(request: Request, q: str = "", db: Session = Depends(get_db)) -> HTMLResponse:
    if not has_movies(db):
        return render(request, "setup.html", {"status": bootstrap_status()})
    return render(request, "search.html", {"query": q, "results": search_movies_local(db, q, limit=80) if (q or '').strip() else []})


@app.get("/register", response_class=HTMLResponse)
def page_register(request: Request) -> HTMLResponse:
    return render(request, "register.html", {})


@app.post("/register", response_class=HTMLResponse)
def page_register_submit(request: Request, email: str = Form(...), password: str = Form(...), db: Session = Depends(get_db)) -> HTMLResponse:
    email = email.lower().strip()
    if db.scalar(select(User).where(User.email == email)):
        return render(request, "register.html", {"error": "Пользователь с таким email уже существует"}, status_code=409)
    user = User(email=email, hashed_password=hash_password(password))
    db.add(user)
    db.commit()
    response = RedirectResponse(url="/favorites", status_code=303)
    response.set_cookie("access_token", create_access_token(user.email), httponly=True, samesite="lax", max_age=settings.access_token_expire_minutes * 60)
    return response


@app.get("/login", response_class=HTMLResponse)
def page_login(request: Request) -> HTMLResponse:
    return render(request, "login.html", {})


@app.post("/login", response_class=HTMLResponse)
def page_login_submit(request: Request, email: str = Form(...), password: str = Form(...), db: Session = Depends(get_db)) -> HTMLResponse:
    user = authenticate_user(db, email, password)
    if not user:
        return render(request, "login.html", {"error": "Неверный email или пароль"}, status_code=401)
    response = RedirectResponse(url="/favorites", status_code=303)
    response.set_cookie("access_token", create_access_token(user.email), httponly=True, samesite="lax", max_age=settings.access_token_expire_minutes * 60)
    return response


@app.post("/logout")
def page_logout() -> RedirectResponse:
    response = RedirectResponse(url="/", status_code=303)
    response.delete_cookie("access_token")
    return response


@app.get("/favorites", response_class=HTMLResponse)
async def page_favorites(request: Request, q: str = "", error: str = "", db: Session = Depends(get_db)) -> HTMLResponse:
    current_user = request.state.current_user
    if current_user is None:
        return RedirectResponse(url="/login", status_code=303)
    page_error = "Можно выбрать максимум 5 любимых фильмов." if error == "limit" else None
    query = (q or "").strip().lower()
    if not query:
        await ensure_curated_catalog_if_needed(db)
        curated_movies = get_curated_movies_from_db(db)
        curated_ids = {movie.id for movie in curated_movies}
        fill = db.scalars(select(Movie).where(Movie.id.notin_(curated_ids)).order_by(Movie.popularity.desc().nullslast()).limit(max(0, 100 - len(curated_movies)))).all()
        search_results = (curated_movies + fill)[:100]
    else:
        search_results = search_movies_local(db, q, limit=100)
    favorites = db.scalars(select(FavoriteMovie).where(FavoriteMovie.user_id == current_user.id).options(joinedload(FavoriteMovie.movie)).order_by(FavoriteMovie.rank.asc())).all()
    return render(request, "favorites.html", {"favorites": favorites, "search_results": search_results, "favorite_movie_ids": {f.movie_id for f in favorites}, "query": q, "error": page_error, "is_curated_mode": not query})


@app.post("/favorites/add/{movie_id}")
def page_add_favorite(movie_id: int, request: Request, db: Session = Depends(get_db)) -> RedirectResponse:
    current_user = request.state.current_user
    if current_user is None:
        return RedirectResponse(url="/login", status_code=303)
    count = db.scalar(select(func.count(FavoriteMovie.id)).where(FavoriteMovie.user_id == current_user.id)) or 0
    if count >= 5:
        return RedirectResponse(url="/favorites?error=limit", status_code=303)
    if db.scalar(select(FavoriteMovie).where(FavoriteMovie.user_id == current_user.id, FavoriteMovie.movie_id == movie_id)) is None:
        db.add(FavoriteMovie(user_id=current_user.id, movie_id=movie_id, rank=count + 1))
        db.commit()
    return RedirectResponse(url="/favorites", status_code=303)


@app.post("/favorites/remove/{movie_id}")
def page_remove_favorite(movie_id: int, request: Request, db: Session = Depends(get_db)) -> RedirectResponse:
    current_user = request.state.current_user
    if current_user is None:
        return RedirectResponse(url="/login", status_code=303)
    favorite = db.scalar(select(FavoriteMovie).where(FavoriteMovie.user_id == current_user.id, FavoriteMovie.movie_id == movie_id))
    if favorite:
        db.delete(favorite)
        db.commit()
        for idx, item in enumerate(db.scalars(select(FavoriteMovie).where(FavoriteMovie.user_id == current_user.id).order_by(FavoriteMovie.created_at.asc())).all(), start=1):
            item.rank = idx
        db.commit()
    return RedirectResponse(url="/favorites", status_code=303)


@app.get("/recommendations", response_class=HTMLResponse)
def page_recommendations(request: Request, db: Session = Depends(get_db)) -> HTMLResponse:
    current_user = request.state.current_user
    if current_user is None:
        return RedirectResponse(url="/login", status_code=303)
    filters = current_filters(request)
    favorites = db.scalars(select(FavoriteMovie).where(FavoriteMovie.user_id == current_user.id).options(joinedload(FavoriteMovie.movie)).order_by(FavoriteMovie.rank.asc())).all()
    recommendations: list[dict[str, Any]] = []
    error = None
    session_id = None
    if favorites:
        try:
            recommendations = recommender.get_user_recommendations(db, current_user.id, top_n=20, filters=filters)
            if recommendations:
                session_id = save_recommendation_session(db, current_user.id, filters, recommendations).id
        except ValueError as exc:
            error = str(exc)
    else:
        error = "Добавьте до 5 любимых фильмов, чтобы получить персональные рекомендации."
    interaction_map = {item.movie_id: item for item in db.scalars(select(UserInteraction).where(UserInteraction.user_id == current_user.id)).all()}
    return render(request, "recommendations.html", {"favorites": favorites, "recommendations": recommendations, "error": error, "interaction_map": interaction_map, "genres": available_genres(db), "filters": filters, "session_id": session_id})


@app.get("/similar/{movie_id}", response_class=HTMLResponse)
def page_similar(movie_id: int, request: Request, db: Session = Depends(get_db)) -> HTMLResponse:
    current_user = request.state.current_user
    if current_user is None:
        return RedirectResponse(url="/login", status_code=303)
    movie = db.get(Movie, movie_id)
    if not movie:
        raise HTTPException(status_code=404, detail="Фильм не найден")
    recs = recommender.get_similar_movies(db, movie_id, top_n=20)
    interaction_map = {item.movie_id: item for item in db.scalars(select(UserInteraction).where(UserInteraction.user_id == current_user.id)).all()}
    return render(request, "similar.html", {"seed_movie": movie, "recommendations": recs, "interaction_map": interaction_map})


@app.post("/feedback/{movie_id}/{action}")
def page_feedback(movie_id: int, action: str, request: Request, db: Session = Depends(get_db)) -> RedirectResponse:
    current_user = request.state.current_user
    if current_user is None:
        return RedirectResponse(url="/login", status_code=303)
    redirect_to = request.headers.get("referer") or "/recommendations"
    if action == "like":
        update_interaction_state(db, current_user.id, movie_id, status="liked", liked=True, rating=8, hidden=False, source_context="web")
    elif action == "dislike":
        update_interaction_state(db, current_user.id, movie_id, status="disliked", liked=False, rating=3, hidden=False, source_context="web")
    elif action == "want":
        update_interaction_state(db, current_user.id, movie_id, status="want_watch", liked=False, hidden=False, source_context="web")
    elif action == "watching":
        update_interaction_state(db, current_user.id, movie_id, status="watching", liked=False, hidden=False, source_context="web")
    elif action == "watched":
        update_interaction_state(db, current_user.id, movie_id, status="watched", liked=False, hidden=False, source_context="web")
    elif action == "hide":
        update_interaction_state(db, current_user.id, movie_id, status="hidden", liked=False, hidden=True, source_context="web")
    return RedirectResponse(url=redirect_to, status_code=303)


@app.post("/rate/{movie_id}")
def page_rate_movie(movie_id: int, request: Request, rating: int = Form(...), db: Session = Depends(get_db)) -> RedirectResponse:
    current_user = request.state.current_user
    if current_user is None:
        return RedirectResponse(url="/login", status_code=303)
    rating = max(1, min(10, int(rating)))
    update_interaction_state(db, current_user.id, movie_id, status="liked" if rating >= 7 else "watched", liked=rating >= 7, rating=rating, hidden=False, source_context="web")
    return RedirectResponse(url=request.headers.get("referer") or "/recommendations", status_code=303)


@app.get("/liked", response_class=HTMLResponse)
def page_liked_movies(request: Request, planned: int = 0, removed: int = 0, db: Session = Depends(get_db)) -> HTMLResponse:
    current_user = request.state.current_user
    if current_user is None:
        return RedirectResponse(url="/login", status_code=303)
    groups = library_groups(db, current_user.id)
    active_plans = active_plans_for_user(db, current_user.id)
    due_plans, future_plans = split_watch_plans(active_plans)
    plan_map = {plan.movie_id: plan for plan in active_plans}
    return render(request, "liked.html", {"liked_items": groups["liked"], "watch_later_items": groups["want_watch"], "watching_items": groups["watching"], "watched_items": groups["watched"], "hidden_items": groups["hidden"], "plan_map": plan_map, "future_plans": future_plans, "due_plans": due_plans, "due_plans_payload": [watch_plan_payload(p) for p in due_plans], "future_plans_payload": [watch_plan_payload(p) for p in future_plans], "planned": bool(planned), "removed": bool(removed), "now_iso": datetime.now().strftime('%Y-%m-%dT%H:%M')})


@app.get("/library", response_class=HTMLResponse)
def page_library(request: Request, db: Session = Depends(get_db)) -> HTMLResponse:
    current_user = request.state.current_user
    if current_user is None:
        return RedirectResponse(url="/login", status_code=303)
    return render(request, "library.html", {"groups": library_groups(db, current_user.id), "plan_map": {plan.movie_id: plan for plan in active_plans_for_user(db, current_user.id)}})


@app.post("/liked/remove/{movie_id}")
def page_remove_liked(movie_id: int, request: Request, db: Session = Depends(get_db)) -> RedirectResponse:
    current_user = request.state.current_user
    if current_user is None:
        return RedirectResponse(url="/login", status_code=303)
    interaction = db.scalar(select(UserInteraction).where(UserInteraction.user_id == current_user.id, UserInteraction.movie_id == movie_id))
    if interaction is not None:
        interaction.liked = False
        if interaction.status == "liked":
            interaction.status = "watched" if interaction.rating else None
    for plan in db.scalars(select(WatchPlan).where(WatchPlan.user_id == current_user.id, WatchPlan.movie_id == movie_id, WatchPlan.is_active.is_(True))).all():
        plan.is_active = False
    db.commit()
    return RedirectResponse(url="/liked?removed=1", status_code=303)


@app.post("/status/{movie_id}/{status}")
def page_set_status(movie_id: int, status: str, request: Request, db: Session = Depends(get_db)) -> RedirectResponse:
    current_user = request.state.current_user
    if current_user is None:
        return RedirectResponse(url="/login", status_code=303)
    if status not in {"want_watch", "watching", "watched", "liked", "hidden", "disliked"}:
        return RedirectResponse(url=request.headers.get("referer") or "/liked", status_code=303)
    update_interaction_state(db, current_user.id, movie_id, status=status, liked=status == "liked", hidden=status == "hidden", source_context="web")
    return RedirectResponse(url=request.headers.get("referer") or "/liked", status_code=303)


@app.post("/liked/plan/{movie_id}")
def page_plan_watch(movie_id: int, request: Request, scheduled_for: str = Form(...), remind_before_minutes: int = Form(0), repeat_rule: str = Form("none"), db: Session = Depends(get_db)) -> RedirectResponse:
    current_user = request.state.current_user
    if current_user is None:
        return RedirectResponse(url="/login", status_code=303)
    movie = db.get(Movie, movie_id)
    if movie is None:
        return RedirectResponse(url="/liked", status_code=303)
    try:
        when = datetime.fromisoformat(scheduled_for)
    except ValueError:
        return RedirectResponse(url="/liked", status_code=303)
    if when <= datetime.now():
        return RedirectResponse(url="/liked", status_code=303)
    for plan in db.scalars(select(WatchPlan).where(WatchPlan.user_id == current_user.id, WatchPlan.movie_id == movie_id, WatchPlan.is_active.is_(True))).all():
        plan.is_active = False
    db.add(WatchPlan(user_id=current_user.id, movie_id=movie_id, scheduled_for=when, remind_before_minutes=max(0, remind_before_minutes), repeat_rule=repeat_rule if repeat_rule in REPEAT_LABELS else "none", is_active=True))
    update_interaction_state(db, current_user.id, movie_id, status="want_watch", hidden=False, source_context="watch_plan")
    db.commit()
    return RedirectResponse(url="/liked?planned=1", status_code=303)


@app.post("/watch-plans/{plan_id}/cancel")
def page_cancel_watch_plan(plan_id: int, request: Request, db: Session = Depends(get_db)) -> RedirectResponse:
    current_user = request.state.current_user
    if current_user is None:
        return RedirectResponse(url="/login", status_code=303)
    plan = db.scalar(select(WatchPlan).where(WatchPlan.id == plan_id, WatchPlan.user_id == current_user.id))
    if plan:
        plan.is_active = False
        db.commit()
    return RedirectResponse(url=request.headers.get("referer") or "/liked", status_code=303)


@app.post("/api/watch-plans/{plan_id}/ack")
def api_ack_watch_plan(plan_id: int, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> dict[str, Any]:
    plan = db.scalar(select(WatchPlan).where(WatchPlan.id == plan_id, WatchPlan.user_id == current_user.id))
    if not plan:
        raise HTTPException(status_code=404, detail="План просмотра не найден")
    now = datetime.now()
    plan.notified_at = now
    plan.last_trigger_at = now
    if plan.repeat_rule == "daily":
        plan.scheduled_for = plan.scheduled_for + timedelta(days=1)
    elif plan.repeat_rule == "weekly":
        plan.scheduled_for = plan.scheduled_for + timedelta(weeks=1)
    else:
        plan.is_active = False
    db.commit()
    return {"message": "Напоминание отмечено как показанное"}


@app.get("/watch-plans/{plan_id}.ics")
def download_watch_plan_ics(plan_id: int, request: Request, db: Session = Depends(get_db)) -> Response:
    current_user = request.state.current_user
    if current_user is None:
        return RedirectResponse(url="/login", status_code=303)
    plan = db.scalar(select(WatchPlan).where(WatchPlan.id == plan_id, WatchPlan.user_id == current_user.id).options(joinedload(WatchPlan.movie)))
    if not plan:
        raise HTTPException(status_code=404, detail="План просмотра не найден")
    start = plan.scheduled_for.strftime('%Y%m%dT%H%M%S')
    end = (plan.scheduled_for + timedelta(hours=2)).strftime('%Y%m%dT%H%M%S')
    body = "\r\n".join(["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//CineMatch//WatchPlan//RU", "BEGIN:VEVENT", f"UID:watch-plan-{plan.id}@cinematch", f"DTSTAMP:{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}", f"DTSTART:{start}", f"DTEND:{end}", f"SUMMARY:Посмотреть {plan.movie.title}", "DESCRIPTION:Запланированный просмотр из CineMatch", "END:VEVENT", "END:VCALENDAR"])
    return Response(content=body, media_type="text/calendar", headers={"Content-Disposition": f"attachment; filename=watch-plan-{plan.id}.ics"})


@app.get("/profile", response_class=HTMLResponse)
def page_profile(request: Request, db: Session = Depends(get_db)) -> HTMLResponse:
    current_user = request.state.current_user
    if current_user is None:
        return RedirectResponse(url="/login", status_code=303)
    return render(request, "profile.html", profile_stats_context(db, current_user.id))


@app.get("/history", response_class=HTMLResponse)
def page_history(request: Request, db: Session = Depends(get_db)) -> HTMLResponse:
    current_user = request.state.current_user
    if current_user is None:
        return RedirectResponse(url="/login", status_code=303)
    stmt = (
        select(RecommendationSession)
        .where(RecommendationSession.user_id == current_user.id)
        .options(joinedload(RecommendationSession.entries).joinedload(RecommendationEntry.movie))
        .order_by(RecommendationSession.generated_at.desc())
        .limit(20)
    )
    sessions = db.execute(stmt).unique().scalars().all()
    return render(request, "history.html", {"sessions": sessions})
