"""
Genre Crossover Map — real-data analysis
Fetches tracks from the maharshipandya/spotify-tracks-dataset (HuggingFace)
for five genres, scores bridge potential, and exports chart + portfolio JSON.
Data is cached to data/spotify_raw.csv after the first run.
"""

import json
import os
import time
import urllib.request
import urllib.error

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------
# 1. Dataset config
# ---------------------------------------------------------------
HF_BASE = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=maharshipandya%2Fspotify-tracks-dataset"
    "&config=default&split=train"
)

# Approximate byte-offsets where each genre block starts in the dataset.
# Each genre has ~900 rows; we fetch all of them.
GENRE_OFFSETS = {
    "hip-hop":       51000,
    "k-pop":         65000,
    "house":         53000,
    "chicago-house": 13000,
    "deep-house":    23000,
    "techno":       109000,
    "drum-and-bass": 27000,
}

GENRE_MAP = {
    "hip-hop":       "hip hop",
    "k-pop":         "k-pop",
    "house":         "house",
    "chicago-house": "house",
    "deep-house":    "house",
    "techno":        "techno",
    "drum-and-bass": "drum-and-bass",
}

CACHE_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "spotify_raw.csv")
TRACKS_PER_GENRE = 50
BATCH_SIZE = 100
REQUEST_DELAY = 1.2  # seconds between API calls


def fetch_genre(label: str, start_offset: int) -> list[dict]:
    rows = []
    offset = start_offset
    while True:
        url = f"{HF_BASE}&offset={offset}&length={BATCH_SIZE}"
        try:
            with urllib.request.urlopen(url, timeout=20) as r:
                data = json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 429:
                print(f"  rate limited at offset {offset}, waiting 10s…")
                time.sleep(10)
                continue
            break
        except Exception:
            break

        batch = [item["row"] for item in data.get("rows", [])]
        if not batch:
            break

        genre_rows = [r for r in batch if r.get("track_genre") == label]
        rows.extend(genre_rows)

        # Stop once we've moved past this genre's block
        if any(r.get("track_genre") != label for r in batch):
            break

        offset += BATCH_SIZE
        time.sleep(REQUEST_DELAY)

    return rows


def load_data() -> pd.DataFrame:
    if os.path.exists(CACHE_PATH):
        print("Loading cached data…")
        return pd.read_csv(CACHE_PATH)

    print("Fetching from HuggingFace (first run — will cache)…")
    all_rows = []
    for label, start in GENRE_OFFSETS.items():
        print(f"  {label}…")
        rows = fetch_genre(label, start)
        print(f"    got {len(rows)} rows")
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    df.to_csv(CACHE_PATH, index=False)
    print(f"Cached {len(df)} rows to {CACHE_PATH}")
    return df


# ---------------------------------------------------------------
# 2. Load + clean
# ---------------------------------------------------------------
raw = load_data()

raw = raw[raw["track_genre"].isin(GENRE_MAP)].copy()
raw["genre"] = raw["track_genre"].map(GENRE_MAP)
raw = raw.rename(columns={"tempo": "bpm", "artists": "artist_name"})
raw = raw[["track_name", "artist_name", "genre", "bpm", "energy", "key", "mode", "popularity"]].dropna()

# Sample up to TRACKS_PER_GENRE per final genre bucket for viz balance
rng = np.random.default_rng(42)
parts = []
for g in raw["genre"].unique():
    sub = raw[raw["genre"] == g]
    if len(sub) > TRACKS_PER_GENRE:
        sub = sub.sample(TRACKS_PER_GENRE, random_state=42)
    parts.append(sub)
df = pd.concat(parts).reset_index(drop=True)

# ---------------------------------------------------------------
# 3. Camelot key from Spotify pitch class + mode
# ---------------------------------------------------------------
CAMELOT = {
    (0,1):"8B",(1,1):"3B",(2,1):"10B",(3,1):"5B",(4,1):"12B",(5,1):"7B",
    (6,1):"2B",(7,1):"9B",(8,1):"4B",(9,1):"11B",(10,1):"6B",(11,1):"1B",
    (0,0):"5A",(1,0):"12A",(2,0):"7A",(3,0):"2A",(4,0):"9A",(5,0):"4A",
    (6,0):"11A",(7,0):"6A",(8,0):"1A",(9,0):"8A",(10,0):"3A",(11,0):"10A",
}
df["camelot"] = df.apply(
    lambda r: CAMELOT.get((int(r["key"]), int(r["mode"])), "1A"), axis=1
)

# ---------------------------------------------------------------
# 4. Effective BPM: Spotify often detects hip hop and DnB at half tempo
# ---------------------------------------------------------------
HALFTIME_GENRES = {"hip hop", "drum-and-bass"}
df["halftime"] = df["genre"].isin(HALFTIME_GENRES) & (df["bpm"] < 120)
df["effective_bpm"] = np.where(df["halftime"], df["bpm"] * 2, df["bpm"])

# ---------------------------------------------------------------
# 5. Bridge score: distance to nearest foreign genre centroid
#    in standardized (effective_bpm, energy) space.
# ---------------------------------------------------------------
feats = df[["effective_bpm", "energy"]].to_numpy(dtype=float)
mu, sd = feats.mean(axis=0), feats.std(axis=0)
Z = (feats - mu) / sd

centroids = {}
for g in df["genre"].unique():
    centroids[g] = Z[df["genre"].to_numpy() == g].mean(axis=0)


def nearest_foreign(i):
    g = df.loc[i, "genre"]
    dists = {k: float(np.linalg.norm(Z[i] - c)) for k, c in centroids.items() if k != g}
    k = min(dists, key=dists.get)
    return k, dists[k]


df[["bridge_to", "bridge_dist"]] = pd.DataFrame(
    [nearest_foreign(i) for i in df.index], index=df.index
)

df["tempo_ok"] = df.apply(
    lambda r: abs(r["effective_bpm"] -
                  (centroids[r["bridge_to"]][0] * sd[0] + mu[0])) /
              max(r["effective_bpm"], 1) <= 0.06, axis=1
)
df["is_bridge"] = (df["bridge_dist"] < 0.60) & df["tempo_ok"]

df.to_csv(os.path.join(os.path.dirname(__file__), "..", "data", "tracks.csv"), index=False)

# ---------------------------------------------------------------
# 6. Genre adjacency matrix
# ---------------------------------------------------------------
adj = pd.DataFrame(
    {a: {b: round(float(np.linalg.norm(centroids[a] - centroids[b])), 2)
         for b in centroids} for a in centroids}
)
adj.to_csv(os.path.join(os.path.dirname(__file__), "..", "output", "genre_adjacency.csv"))

# ---------------------------------------------------------------
# 7. Chart
# ---------------------------------------------------------------
COLORS = {
    "hip hop":        "#E8B04B",
    "k-pop":          "#FF7EB6",
    "house":          "#6EE7B7",
    "techno":         "#9F8FFF",
    "drum-and-bass":  "#67C8FF",
}

fig, ax = plt.subplots(figsize=(10, 6.5), dpi=160)
fig.patch.set_facecolor("#15171F")
ax.set_facecolor("#15171F")
for g, c in COLORS.items():
    sub = df[df["genre"] == g]
    ax.scatter(sub["effective_bpm"], sub["energy"], s=42, c=c, alpha=0.85,
               edgecolors="none", label=g)
bridges = df[df["is_bridge"]]
ax.scatter(bridges["effective_bpm"], bridges["energy"], s=130,
           facecolors="none", edgecolors="#EDEAE3", linewidths=1.2,
           label="bridge tracks")
ax.set_xlabel("effective BPM", color="#9AA0AE")
ax.set_ylabel("energy", color="#9AA0AE")
ax.set_title("Where five genres share a pocket", color="#EDEAE3",
             fontsize=14, pad=14)
ax.tick_params(colors="#9AA0AE")
for s in ax.spines.values():
    s.set_color("#2C3040")
leg = ax.legend(facecolor="#1D2029", edgecolor="#2C3040", labelcolor="#EDEAE3")
plt.tight_layout()
plt.savefig(
    os.path.join(os.path.dirname(__file__), "..", "output", "genre_crossover_map.png"),
    facecolor=fig.get_facecolor()
)

# ---------------------------------------------------------------
# 8. Portfolio embed JSON
# ---------------------------------------------------------------
embed = [
    dict(
        t=r.track_name,
        a=r.artist_name,
        g=r.genre,
        b=round(r.bpm, 1),
        eb=round(r.effective_bpm, 1),
        e=r.energy,
        k=r.camelot,
        pop=int(r.popularity),
        br=bool(r.is_bridge),
        to=r.bridge_to if r.is_bridge else "",
    )
    for r in df.itertuples()
]
with open(os.path.join(os.path.dirname(__file__), "..", "output", "embed_data.json"), "w") as f:
    json.dump(embed, f, separators=(",", ":"))

print(f"tracks: {len(df)} | bridges: {int(df['is_bridge'].sum())}")
print(adj.round(2))
