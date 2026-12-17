from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

file = Path(__file__).with_name("lab1_DS.csv")
x_col = 0
y_col = 1

df = pd.read_csv(file, sep=None, engine="python", encoding="utf-8-sig")
df = df.apply(pd.to_numeric, errors="coerce")
print(df.agg(["count", "min", "max", "mean"]).T)

data = df.iloc[:, [x_col, y_col]].dropna()
x, y = data.to_numpy(dtype=float).T
dx = x - x.mean()
if not np.any(dx):
    raise ValueError("Нужны разные значения X")
k = np.sum(dx * (y - y.mean())) / np.sum(dx ** 2)
b = y.mean() - k * x.mean()
print(f"Y = {k:.4f} X {b:+.4f}")

plt.rcParams["font.family"] = "DejaVu Sans"
labels = {"YearsExperience": "Стаж, лет", "Salary": "Зарплата"}
for i, title in enumerate(["Исходные данные", "Линейная регрессия", "Квадраты ошибок"]):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(x, y, label="Наблюдения", zorder=3)
    ax.set_title(title)
    ax.set_xlabel(labels.get(data.columns[0], data.columns[0]))
    ax.set_ylabel(labels.get(data.columns[1], data.columns[1]))
    if i > 0:
        line = np.array([x.min(), x.max()])
        ax.plot(line, k * line + b, color="crimson", label="Прямая МНК")
    ax.margins(x=0.1, y=0.08)
    ax.legend()
    fig.tight_layout()

ax.autoscale(False)
for xi, yi in zip(x, y):
    pred = k * xi + b
    square = Rectangle((xi, min(yi, pred)), 0, abs(yi - pred), fill=False,
                       hatch="///", edgecolor="teal", alpha=0.65)
    ax.add_patch(square)


def resize(event=None):
    # Переводим высоту квадрата из единиц Y в единицы X.
    scale = ax.transData.get_affine().get_matrix()
    for box in ax.patches:
        direction = 1 if box.get_x() <= np.mean(ax.get_xlim()) else -1
        box.set_width(direction * box.get_height() * abs(scale[1, 1] / scale[0, 0]))


resize()
fig.canvas.mpl_connect("resize_event", resize)
ax.callbacks.connect("xlim_changed", resize)
ax.callbacks.connect("ylim_changed", resize)
plt.show()
