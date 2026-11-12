import requests
import json
import os
from dotenv import load_dotenv
from pathlib import Path
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

CLIENT_ID = os.getenv("MAL_CLIENT_ID")
if not CLIENT_ID:
    raise ValueError("MAL_CLIENT_ID is not set")

URL = os.getenv("MAL_URL")
if not URL:
    raise ValueError("MAL_URL is not set")

PARAMS = {
    "fields": "list_status, num_episodes, genres, mean, media_type, start_season, popularity, num_list_users, source, studios, rating, average_episode_duration, num_scoring_users",
    "limit": 1000,
    "nsfw": "true"
}
keep = ["completed", "watching"]
headers = {"X-MAL-CLIENT-ID": CLIENT_ID}
response = requests.get(URL, headers=headers, params=PARAMS)
data = response.json()

RAW_JSON_FILE = "animelist.json"
CLEANED_JSON_FILE = "cleaned_anime.json"


def clean_data(data):
    counter = 0
    items = []
    print("Cleaning data...")
    for i in data["data"]:
        if i["list_status"]["status"] in keep:
            items.append({
                "id": i["node"]["id"],
                "title": i["node"]["title"],
                "my_score": i["list_status"]["score"],
                "status": i["list_status"]["status"],
                "episodes": i["node"].get("num_episodes"),
                "genres": [g["name"] for g in i["node"].get("genres", [])],
                "studios": [s["name"] for s in i["node"].get("studios", [])],
                "mean": i["node"].get("mean"),
                "media_type": i["node"].get("media_type"),
                "start_season": i["node"].get("start_season"),
                "popularity": i["node"].get("popularity"),
                "num_list_users": i["node"].get("num_list_users"),
                "num_scoring_users": i["node"].get("num_scoring_users"),
                "source": i["node"].get("source"),
                "rating": i["node"].get("rating"),
                "avg_ep_duration": i["node"].get("average_episode_duration"),
            })
            counter += 1
    print("Data cleaned successfully")
    return items, counter

try:
    with open(RAW_JSON_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        items, counter = clean_data(data)
    with open(CLEANED_JSON_FILE, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2)
        print("Data saved to", CLEANED_JSON_FILE)
        print("Total entries:", counter)

except Exception as e:
    print(e)
