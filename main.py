"""python main.py — 逐个训练四个数据集，所有训练参数共用。"""
from pathlib import Path

from mtdr.data import load_scene
from mtdr.engine import train
from datetime import datetime

ROOT = Path(__file__).resolve().parent
EPOCHS = 90
SEED = 2021

SIGMA = 3.0  # The standard deviation of the spatial neighborhood, measured in pixels.
CLIP = 1.8   # Control the input dynamic range.

#  The number and compactness of the SLIC target area.
DATASETS = {
    "tianhe":   (1200, 10),
    "shuguang": (1200, 10),
    "river":    (1000, 20),
    "texas":    (1800, 20),
}


def main():
    for i, (name, (segments, compactness)) in enumerate(DATASETS.items(), 1):
        print(f"\n[{i}/{len(DATASETS)}] {name} | {EPOCHS} epochs", flush=True)
        scene = load_scene(ROOT / "dataset", name, segments, compactness, SIGMA, CLIP)
        train(
            scene, ROOT / f"results_{datetime.now():%Y-%m-%d}" / name,
            epochs=EPOCHS, seed=SEED, lr=1e-4,
            alpha_max=0.99, k=0.005, eta_max=0.5, rpca_lambda=0.5, gamma=0.5,
        )
    print(f"\nTraining complete. Results saved to {ROOT / 'results'}")


if __name__ == "__main__":
    main()
