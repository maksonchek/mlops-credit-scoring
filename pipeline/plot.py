"""Построение графика для сравнения моделей на одних и тех же заявках."""
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def compare_test_metrics():
    results = pd.read_csv("results/comparison.csv")
    test = results[results.split == "test"].set_index("model")
    test = test.loc[["original", *test.index.drop("original")]]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.9))
    metrics = {"roc_auc": "ROC-AUC", "average_precision": "Average Precision", "precision": "Precision", "recall": "Recall"}
    colors = ["#245581", "#058376"]
    for ax, (metric, title) in zip(axes, metrics.items()):
        values = test[metric].to_numpy()
        bars = ax.bar([0, 1], values, width=.63, color=colors)
        ax.bar_label(bars, labels=[f"{value:.4f}" for value in values], padding=5, fontsize=11)
        ax.set_ylim(0, max(values) * 1.24)
        ax.set_title(title, fontsize=13, pad=10, fontweight="bold")
        ax.set_xticks([0, 1], ["Исходная", "Кандидат"])
        ax.set_yticks([])
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#bac8d1")
        ax.tick_params(length=0, pad=9)
    fig.suptitle("Оценка на 10 000 заявок  /  279 дефолтов", fontsize=16, y=.96)
    fig.text(.5, .04, "У каждой модели свой порог. Шкала каждого графика начинается с нуля.", ha="center", color="#455e73")
    fig.subplots_adjust(left=.03, right=.97, bottom=.22, top=.73, wspace=.28)
    fig.savefig("results/test.png", dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    compare_test_metrics()
