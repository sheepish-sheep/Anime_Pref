import requests
import os
from dotenv import load_dotenv
from pathlib import Path
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

CLIENT_ID = os.getenv("MAL_CLIENT_ID")
if not CLIENT_ID:
    raise ValueError("MAL_CLIENT_ID is not set")
BASE_URL = "https://api.myanimelist.net/v2"
FIELDS = "list_status,num_episodes,genres,mean,media_type,start_season,popularity,num_list_users,source,studios,rating,average_episode_duration,num_scoring_users"
ANIME_FIELDS = "num_episodes,genres,mean,media_type,start_season,popularity,num_list_users,source,studios,rating,average_episode_duration,num_scoring_users,main_picture"
HEADERS = {"X-MAL-CLIENT-ID": CLIENT_ID}


# 
def fetch_user_list(username: str):
    url = f"{BASE_URL}/users/{username}/animelist"
    items = []
    params = {"fields": FIELDS, "limit": 1000, "nsfw": "true"}
    while url:
        response = requests.get(url, headers=HEADERS, params=params)
        response.raise_for_status()
        data = response.json()
        items += data["data"]
        url = data["paging"].get("next")
        params = None
    return items


def fetch_anime(anime_id: int):
    url = f"{BASE_URL}/anime/{anime_id}"
    params = {"fields": ANIME_FIELDS}
    response = requests.get(url, headers=HEADERS, params=params)
    response.raise_for_status()
    return response.json()


def search_anime(query: str, limit: int = 10):
    if len(query.strip()) < 3: return []
    url = f"{BASE_URL}/anime"
    params = {"q": query, "limit": limit, "fields": ANIME_FIELDS, "nsfw": "true"}
    response = requests.get(url, headers=HEADERS, params=params)
    response.raise_for_status()
    data = response.json()
    return [item["node"] for item in data["data"]]

    
