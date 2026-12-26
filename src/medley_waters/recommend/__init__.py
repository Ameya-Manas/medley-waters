"""Recommendation systems (SPEC section U).

    from medley_waters import recommend

    rec = recommend.train("ratings.csv", items="movies.csv")  # compare, pick, refit (Ray)
    rec.recommend(user="42")              # top 10 for a known user (seen items left out)
    rec.recommend(items=["1193", "661"])  # for an anonymous history
    rec.similar("1193")                   # items like this one
    rec.save("mw-models/movies-recommender"); recommend.load(...)
    recommend.serve("mw-models/movies-recommender")   # Ray Serve endpoint

Importing this module is light: PyTorch loads only when a model trains.
"""
from __future__ import annotations

from .data import Interactions, detect_columns, detect_feedback, load_interactions, split_interactions
from .evaluate import ranking_metrics
from .models import ALGORITHMS, MODELS, make_model
from .later import score_later
from .recommender import (Recommender, is_recommender, list_recommenders, load_recommender,
                          train_recommender)
from .study import run_study

train = train_recommender
load = load_recommender


def serve(model, **kwargs):
    from .serving import serve_recommender

    return serve_recommender(model, **kwargs)


__all__ = ["ALGORITHMS", "Interactions", "MODELS", "Recommender", "detect_columns", "detect_feedback",
           "is_recommender", "list_recommenders", "load", "load_interactions", "load_recommender",
           "make_model", "ranking_metrics", "run_study", "score_later", "serve", "split_interactions", "train", "train_recommender"]
