import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api.mal import fetch_user_list
from api.features import clean_item

KEEP = ["completed", "watching"]
OUT = ROOT / "Data" / "cleaned_anime.json"

username = sys.argv[1]

items = []
for i in fetch_user_list(username):
    if i["list_status"]["status"] in KEEP:
        show = clean_item(i["node"])
        show["my_score"] = i["list_status"]["score"]
        show["status"] = i["list_status"]["status"]
        items.append(show)

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(items, f, indent=2)

print("Saved", len(items), "shows for", username)