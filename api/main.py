import requests
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.features import build_row, clean_item
from api.mal import fetch_anime, search_anime
from api.store import load_meta, load_model
from api.training import ensure_trained

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

status = {}

@app.get("/search")
def search(q: str):
    return search_anime(q)

@app.get("/users/{username}/predict/{anime_id}")
def predict(username: str, anime_id: int, model: str = "lasso"):
    meta = load_meta(username)
    if meta is None:
        raise HTTPException(404, "User not trained yet")
    if model not in meta["models"]:
        raise HTTPException(400, "Unknown model")
    try:
        show = clean_item(fetch_anime(anime_id))
    except requests.HTTPError:
        raise HTTPException(404, "Anime not found")
    saved = load_model(username, model)
    row = build_row(show, saved["cols"], saved["fill"])
    score = float(saved["pipe"].predict([row])[0])
    return {
        "title": show["title"],
        "mean": show["mean"],
        "model": model,
        "score": round(score, 2),
    }

def run_training(username):
    try:
        ensure_trained(username)
        status[username] = {"state": "ready"}
    except requests.HTTPError as e:
        code = e.response.status_code
        messages = {404: "MAL user not found", 403: "This list is private"}
        status[username] = {"state": "error", "message": messages.get(code, "MAL request failed")}
    except Exception as e:
        status[username] = {"state": "error", "message": str(e)}

@app.post("/users/{username}/train")
def train(username: str, background: BackgroundTasks):
    username = username.lower()
    if status.get(username) == {"state": "training"}:
        return status[username]
    status[username] = {"state": "training"}
    background.add_task(run_training, username)
    return status[username]

@app.get("/users/{username}/status")
def get_status(username: str):
    username = username.lower()
    current = status.get(username)
    if current and current["state"] != "ready":
        return current
    meta = load_meta(username)
    if meta is None:
        return {"state": "none"}
    return {
        "state": "ready",
        "n_shows": meta["n_shows"],
        "trained_at": meta["trained_at"],
        "models": meta["models"],
    }