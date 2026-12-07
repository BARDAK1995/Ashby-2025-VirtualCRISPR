"""Round 4 integrity re-run: rebuild splits -> tensor store -> baselines -> set ranker -> retrieval -> hybrid/leaderboard."""
import json
import os
import sys
import time

os.environ["VCRISPR_USE_CURATED_CARDS"] = "0"
t0 = time.perf_counter()


def log(msg):
    print(f"[{time.perf_counter() - t0:8.1f}s] {msg}", flush=True)


from vcrispr.benchmark.build_v2 import build_all_v2_artifacts

s = build_all_v2_artifacts()
log(f"build_v2 done: {json.dumps(s, default=str)}")

from vcrispr.engine.tensor_store import build_tensor_store

build_tensor_store()
log("tensor_store built")

# Invalidate retrieval cache built on old splits
from vcrispr import DATA_V2_DIR

for f in (DATA_V2_DIR / "predictions_rag").glob("summer_train_*"):
    f.unlink()
log("retrieval cache cleared")

from vcrispr.models.baselines import run_all_baselines

b = run_all_baselines()
log(f"baselines done: b2_best_iteration={b.get('b2_best_iteration')} blend={b.get('b2_gbdt_blend_weight')}")

from vcrispr.models.set_ranker import run_set_ranker_suite

r = run_set_ranker_suite()
log("set ranker done: ensemble seeds=" + json.dumps(r["ensemble_seeds"], default=str))
log("ablation seeds=" + json.dumps(r["ablation_seeds"], default=str))

from vcrispr.rag.summer_retriever import build_and_score_summer_knn

build_and_score_summer_knn()
log("retrieval scored")

from vcrispr.reporting.run_step2b_final import run_all

run_all()
log("hybrid + leaderboard done")
