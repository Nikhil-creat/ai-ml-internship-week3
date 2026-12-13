"""Measures scoring latency of the saved model. Run:  python benchmark.py"""
import statistics
import time
import pandas as pd
from churn_toolkit.predictor import Predictor

p = Predictor()
df = pd.read_csv("customer_churn_cleaned.csv")
one = df.sample(1, random_state=0)
p.score(one)                                              # warm-up
times = []
for _ in range(200):
    t = time.perf_counter(); p.score(one); times.append((time.perf_counter() - t) * 1000)
times.sort()
batch = df.head(1000)
t = time.perf_counter(); p.score(batch); b = time.perf_counter() - t
print(f"single customer (with reasons): p50 {statistics.median(times):.1f} ms | p95 {times[int(0.95 * len(times))]:.1f} ms")
print(f"batch of 1000 customers: {b * 1000:.0f} ms ({1000 / b:.0f} customers per second)")
