import hashlib
import json
import re
from pathlib import Path

import joblib

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
_cache = {}


def user_dir(username):
    username = username.lower()
    if not re.fullmatch(r"[a-z0-9_-]+", username):
        raise ValueError("Invalid username")
    path = MODELS_DIR / username
    path.mkdir(parents=True, exist_ok=True)
    return path

def save_model(username, model_id, obj):
    joblib.dump(obj, user_dir(username) / f"{model_id}.joblib")
    print("save_model ran")

def load_model(username, model_id):
    key = (username.lower(), model_id)
    if key not in _cache:
        _cache[key] = joblib.load(user_dir(username) / f"{model_id}.joblib")
    return _cache[key]

def save_meta(username, meta):
    with open(user_dir(username) / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("save_meta ran")

def load_meta(username):
    path = user_dir(username) / "meta.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
    print("load_meta ran")

def clear_cache(username):
    for key in list(_cache):
        if key[0] == username:
            _cache.pop(key)
    print("clear_cache ran")

def list_hash(items):
    pairs = sorted((i["node"]["id"], i["list_status"]["score"]) for i in items)
    return hashlib.sha256(json.dumps(pairs).encode()).hexdigest()
