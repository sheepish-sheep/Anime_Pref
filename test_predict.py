from api.mal import search_anime, fetch_anime
from api.features import clean_item, build_row
from api.store import load_model, load_meta

USER = "_sheepish_"
for s in search_anime("frieren"):
    print(s["id"], s["title"])
anime_id = int(input("id: "))
show = clean_item(fetch_anime(anime_id))
print(show["title"], "| MAL mean:", show["mean"])
for model_id in load_meta(USER)["models"]:
    saved = load_model(USER, model_id)
    row = build_row(show, saved["cols"], saved["fill"])
    score = saved["pipe"].predict([row])[0]
    print(model_id, round(score, 2))