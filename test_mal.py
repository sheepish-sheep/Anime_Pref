from api.mal import fetch_user_list, fetch_anime, search_anime

items = fetch_user_list("sheepishjoker")
print(len(items), items[0]["node"]["title"], items[0]["list_status"]["score"])
print(fetch_anime(52991)["title"])
print([a["title"] for a in search_anime("frieren")])