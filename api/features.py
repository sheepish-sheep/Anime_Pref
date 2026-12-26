import numpy as np

NUMERIC = ["episodes", "mean", "year", "popularity", "log_members", "log_scorers", "ep_minutes"]

def clean_item(node):
    return {
        "id": node["id"],
        "title": node["title"],
        "episodes": node.get("num_episodes"),
        "genres": [g["name"] for g in node.get("genres", [])],
        "studios": [s["name"] for s in node.get("studios", [])],
        "mean": node.get("mean"),
        "media_type": node.get("media_type"),
        "start_season": node.get("start_season"),
        "popularity": node.get("popularity"),
        "num_list_users": node.get("num_list_users"),
        "num_scoring_users": node.get("num_scoring_users"),
        "source": node.get("source"),
        "rating": node.get("rating"),
        "avg_ep_duration": node.get("average_episode_duration"),
    }

def make_columns(shows):
    feat = set()
    for show in shows:
        for g in show["genres"]:
            feat.add(f"genre_{g}")
        for s in show["studios"]:
            feat.add(f"studio_{s}")
        feat.add(f"src_{show['source'] or 'unknown'}")
        feat.add(f"type_{show['media_type'] or 'unknown'}")
        feat.add(f"rating_{show['rating'] or 'unknown'}")
    return NUMERIC + sorted(feat)

def build_row(show, cols, fill):
    arr = np.zeros(len(cols))
    members = show["num_list_users"]
    scorers = show["num_scoring_users"]
    values = {
        "episodes": show["episodes"] or None,
        "mean": show["mean"],
        "year": (show["start_season"] or {}).get("year"),
        "popularity": show["popularity"],
        "log_members": np.log1p(members) if members else None,
        "log_scorers": np.log1p(scorers) if scorers else None,
        
        "ep_minutes": (show["avg_ep_duration"] or 0) / 60 or None,
    }

    for g in show["genres"]:
        values[f"genre_{g}"] = 1
    for s in show["studios"]:
        values[f"studio_{s}"] = 1
    values[f"src_{show['source'] or 'unknown'}"] = 1
    values[f"type_{show['media_type'] or 'unknown'}"] = 1
    values[f"rating_{show['rating'] or 'unknown'}"] = 1

    for i, col in enumerate(cols):
        value = values.get(col)
        if value is not None:
            arr[i] = value
        elif col in fill:
            arr[i] = fill[col]
    return arr

def build_matrix(shows, cols, fill):
    final_matrix = np.zeros((len(shows), len(cols)))
    for i, show in enumerate(shows):
        onerow = build_row(show, cols, fill)
        final_matrix[i] = onerow
    return final_matrix