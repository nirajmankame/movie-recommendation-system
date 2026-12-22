"""Command-line interface for the Movie Recommendation System."""

from __future__ import annotations

import argparse
from pathlib import Path

from recommender import MovieRecommender

BASE_DIR = Path(__file__).resolve().parent.parent
MOVIES_PATH = BASE_DIR / "data" / "movies.csv"
RATINGS_PATH = BASE_DIR / "data" / "ratings.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description="Content-based & User-Item Movie Recommendation System.")
    parser.add_argument("--mode", choices=["content", "user", "hybrid"], default="hybrid")
    parser.add_argument("--movie", type=str, default="Inception", help="Seed movie title for content/hybrid mode")
    parser.add_argument("--user", type=int, default=1, help="User ID for user/hybrid mode")
    parser.add_argument("--top", type=int, default=5, help="Number of recommendations to display")
    args = parser.parse_args()

    rec = MovieRecommender.from_csv(MOVIES_PATH, RATINGS_PATH)

    if args.mode == "content":
        print(f"=== Content-Based Recommendations for '{args.movie}' ===")
        df = rec.recommend_content_based(args.movie, top_n=args.top)
    elif args.mode == "user":
        print(f"=== User-Item Collaborative Recommendations for User {args.user} ===")
        df = rec.recommend_user_based(args.user, top_n=args.top)
    else:
        print(f"=== Hybrid Recommendations (User {args.user} + '{args.movie}') ===")
        df = rec.recommend_hybrid(args.user, args.movie, top_n=args.top)

    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
