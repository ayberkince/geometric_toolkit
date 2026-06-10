#!/usr/bin/env python3
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.geometry.pointcloud import load_off_and_sample, normalize_points
from src.geometry.topology import compute_betti

def classify_object(off_file, n_points=800, threshold_beta1=2.5):
    points = load_off_and_sample(off_file, n_points)
    points = normalize_points(points)
    betti = compute_betti(points, persistence_threshold=0.25)
    beta1 = betti[1]
    if beta1 < threshold_beta1:
        return "chair", beta1
    else:
        return "table", beta1

if __name__ == "__main__":
    chair_file = "data/chair_0001.off"
    table_file = "data/table_0001.off"
    label, b1 = classify_object(chair_file)
    print(f"{chair_file} → {label} (β₁={b1})")
    label, b1 = classify_object(table_file)
    print(f"{table_file} → {label} (β₁={b1})")