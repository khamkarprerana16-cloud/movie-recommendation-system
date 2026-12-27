# Movie Recommendation System

A content-based recommender that suggests 5 movies with plot descriptions similar to the one you pick.

**Live app:** https://movie-recommendation-system-gk0s.onrender.com
![App screenshot](screenshot.png)

## How it works

1. Movie overviews are cleaned (lowercase, punctuation and common stopwords removed).
2. TF-IDF turns each overview into a vector (up to 3,000 features, single words and word pairs).
3. Cosine similarity finds the movies closest to the selected one.
4. A Streamlit interface shows the top 5 matches.

## Tech stack

Python, Pandas, scikit-learn, Streamlit, Render

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project files

| File | Purpose |
|---|---|
| `app.py` | Streamlit app |
| `clean_movies.csv` | Preprocessed data used by the app |
| `tmdb_5000_movies.csv` | Original dataset |
| `task1.py` to `task5.py` | Step-by-step development scripts |

## Dataset

[TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) from Kaggle.

## Limitations

Recommendations use only the plot overview, not genre, cast or ratings.

---

Built as part of Tutedude's Generative AI course.
