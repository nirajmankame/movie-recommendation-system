# Movie Recommendation System

A personalized movie recommendation engine built with **Python**, **Pandas**, and **NumPy**. Supports **content-based filtering** (TF-IDF + cosine similarity), **user-item collaborative filtering** (user-user cosine similarity), and **hybrid recommendations**.

## Features
- **Content-Based Filtering**: Ranks movies by cosine similarity across weighted genres, directors, and keywords.
- **User-Item Collaborative Filtering**: Builds a user-item rating matrix and predicts ratings for unseen movies based on similar users.
- **Hybrid Mode**: Combines content similarity and collaborative predicted ratings for balanced suggestions.

## Project Structure
```text
movie-recommendation-system/
├── data/
│   ├── movies.csv          # Movie metadata (genres, director, keywords, year)
│   └── ratings.csv         # Sample user-movie rating matrix
├── src/
│   ├── recommender.py      # Content-based, collaborative, and hybrid engine
│   └── app.py              # CLI interface
└── requirements.txt
```

## Setup & Usage
```bash
pip install -r requirements.txt

# Content-based recommendations
python src/app.py --mode content --movie "Inception" --top 5

# User-item collaborative recommendations
python src/app.py --mode user --user 1 --top 5

# Hybrid recommendations
python src/app.py --mode hybrid --user 1 --movie "Inception" --top 5
```
