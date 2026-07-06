# Genre Crossover Map

**Where do hip hop, k-pop, house, techno, and drum-and-bass share a pocket — and which tracks bridge them in an open-format DJ set?**

This repo treats set-building as a data problem. Every DJ knows some blends "just work"; this project quantifies why, using the two features that govern mixability (tempo and energy), plus harmonic key.

![Genre crossover map](output/genre_crossover_map.png)

## What it shows

Five genres plotted by tempo and energy using real Spotify data. The adjacency matrix tells the story:

- **House and techno share almost the same space** (centroid distance: 0.23)
- **Hip hop and drum-and-bass are mirror images** — Spotify often detects both at half their playable tempo, and when you normalize, they land in the same pocket. The records that cross between them are the bridge tracks worth knowing.
- **K-pop sits between house and techno** (0.28–0.37), making it the most crossover-friendly genre in the set.

Ringed points on the chart are bridge tracks: songs that sit inside a neighboring genre's pocket within a ±6% pitch-fader tempo delta.

## Analysis

1. **Feature space.** Each track plotted as (normalized tempo, energy). Tempo is corrected for Spotify's half-tempo detection, which affects both hip hop and DnB tracks.
2. **Genre pockets.** Each genre's centroid in standardized feature space. Pairwise centroid distances give the **genre adjacency matrix**.
3. **Bridge tracks.** A track is a bridge when it sits closer to a foreign genre's centroid than most of its own genre does, and the tempo gap is within ±6%.
4. **Harmonic layer (roadmap).** Camelot-wheel adjacency to rank bridge candidates by key compatibility — data is already computed, visualization pending.

## Data

Real audio features from [maharshipandya/spotify-tracks-dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) via HuggingFace. Fetched on first run and cached locally. ~250 tracks across 5 genres.

## Run it

```bash
pip install -r requirements.txt
python src/run_analysis.py   # fetches data on first run, then uses cache
```

Outputs:
- `data/spotify_raw.csv` — cached raw data (first run only)
- `data/tracks.csv` — processed track library with bridge scores
- `output/genre_crossover_map.png` — the chart
- `output/genre_adjacency.csv` — pairwise genre distances
- `output/embed_data.json` — powers the interactive map on my portfolio site

## Roadmap

- [ ] Camelot-aware transition planner CLI
- [ ] AR aging buckets for set-planning (current track → ranked next-track suggestions)
- [ ] Interactive D3 version with audio previews
- [ ] Rekordbox XML export integration (score your actual crates)

---

*Part of my analytics portfolio. [More work here](https://github.com/ratulesrar3).*
