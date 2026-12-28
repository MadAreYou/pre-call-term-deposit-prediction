"""Build vector charts from the recorded assessment aggregates (standard library only)."""

import json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = json.loads((ROOT / "results/assessment_results.json").read_text())
FIGURES = ROOT / "figures"
INK = "#172b4d"
MUTED = "#4d627b"
TEAL = "#087f8c"
BLUE = "#2855a6"
ORANGE = "#b76624"
GRID = "#d8e2eb"


class Chart:
    def __init__(self, width, height, title, description):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(description)}</desc>',
            f'<rect width="{width}" height="{height}" fill="#ffffff" rx="12" stroke="{GRID}"/>',
            '<g font-family="Arial, Helvetica, sans-serif">',
        ]

    def text(self, x, y, value, size=15, color=INK, bold=False, anchor="start"):
        weight = "700" if bold else "400"
        self.parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(value))}</text>')

    def rect(self, x, y, width, height, color, radius=4):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{width:.3f}" height="{height}" rx="{radius}" fill="{color}"/>')

    def line(self, x1, y1, x2, y2, color=GRID, width=1, dash=""):
        dashed = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(f'<line x1="{x1:.3f}" y1="{y1:.3f}" x2="{x2:.3f}" y2="{y2:.3f}" stroke="{color}" stroke-width="{width}"{dashed}/>')

    def dot(self, x, y, color, radius=5):
        self.parts.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{radius}" fill="{color}"/>')

    def polyline(self, points, color):
        coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        self.parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>')

    def save(self, name):
        self.parts.append("</g></svg>")
        (FIGURES / name).write_text("\n".join(self.parts) + "\n", encoding="utf-8")


def pct(numerator, denominator):
    return 100 * numerator / denominator


def recall(confusion):
    return pct(confusion["tp"], confusion["tp"] + confusion["fn"])


def test_performance():
    final = RESULTS["final_model"]
    matrix = final["test_confusion"]
    total = sum(matrix.values())
    accuracy = pct(matrix["tn"] + matrix["tp"], total)
    baseline = pct(matrix["tn"] + matrix["fp"], total)
    groups = final["housing_groups"]
    plot = Chart(960, 440, "The accuracy-recall gap", "Held-out test accuracy versus a majority baseline and positive recall overall and by housing group.")
    plot.text(34, 44, "The accuracy–recall gap", 27, bold=True)
    plot.text(34, 70, f"Reserved test set · {total:,} records · threshold {RESULTS['threshold']}", 15, MUTED)
    plot.text(34, 116, "Overall performance", 19, bold=True)
    plot.text(507, 116, "Recall by housing-loan group", 19, bold=True)
    plot.line(477, 103, 477, 347)

    def bar(x, y, label, value, color, detail=""):
        plot.text(x, y, label, 15, bold=True)
        plot.text(x + 410, y, f"{value:.2f}%", 15, color, bold=True, anchor="end")
        plot.rect(x, y + 10, 410, 15, "#e9eff4")
        plot.rect(x, y + 10, 410 * value / 100, 15, color)
        if detail:
            plot.text(x, y + 44, detail, 13, MUTED)

    bar(34, 152, "Final model accuracy", accuracy, BLUE)
    bar(34, 212, "Majority baseline accuracy", baseline, MUTED)
    bar(34, 272, "Positive-class recall", recall(matrix), TEAL, f"{matrix['tp']} of {matrix['tp'] + matrix['fn']} positive cases detected")
    bar(507, 152, "Housing code 0", recall(groups["0"]), TEAL, "85 of 331 positive cases detected")
    bar(507, 225, "Housing code 1", recall(groups["1"]), ORANGE, "12 of 194 positive cases detected")
    plot.text(507, 314, f"{recall(groups['0']) - recall(groups['1']):.2f} pp recall gap", 17, ORANGE, bold=True)
    for x in (34, 507):
        plot.line(x, 338, x + 410, 338)
        for value in (0, 25, 50, 75, 100):
            pos = x + value * 4.1
            plot.line(pos, 338, pos, 343)
            plot.text(pos, 359, f"{value}%", 12, MUTED, anchor="middle")
    plot.rect(34, 382, 883, 34, "#edf5f6", 5)
    plot.text(48, 404, f"The model missed {matrix['fn']} positive cases and improved accuracy by only {accuracy - baseline:.2f} percentage points.", 15, INK, bold=True)
    plot.save("test-performance.svg")


def architecture_comparison():
    plot = Chart(960, 492, "Comparison of eight neural network architectures", "Final validation binary cross-entropy and positive recall. Model 3 is selected.")
    plot.text(34, 44, "Architecture exploration", 27, bold=True)
    plot.text(34, 69, "Same validation data · 80 epochs · Adam · batch size 32 · threshold 0.5", 15, MUTED)
    loss_x, loss_width = 250, 257
    recall_x, recall_width = 650, 250
    plot.text(34, 110, "Hidden ReLU units", 16, bold=True)
    plot.text(loss_x, 110, "Validation BCE ↓", 16, bold=True)
    plot.text(recall_x, 110, "Positive recall ↑", 16, bold=True)
    for tick in (.320, .325, .330, .335, .340, .345):
        x = loss_x + (tick - .320) / .025 * loss_width
        plot.line(x, 142, x, 424)
        plot.text(x, 135, f"{tick:.3f}", 11, MUTED, anchor="middle")
    for tick in (0, 5, 10, 15, 20):
        x = recall_x + tick / 20 * recall_width
        plot.line(x, 142, x, 424)
        plot.text(x, 135, f"{tick}%", 11, MUTED, anchor="middle")
    for index, row in enumerate(RESULTS["architectures"]):
        y = 159 + index * 35
        chosen = row["model"] == 3
        color = TEAL if chosen else BLUE
        if chosen:
            plot.rect(24, y - 16, 913, 28, "#edf5f6", 4)
        layers = " → ".join(map(str, row["hidden_layers"]))
        plot.text(34, y + 5, f"M{row['model']}  ·  {layers}", 15, INK, bold=chosen)
        if chosen:
            plot.text(172, y + 5, "Selected", 12, TEAL, bold=True)
        loss = row["validation_bce"]
        positive_recall = row["positive_recall_pct"]
        plot.dot(loss_x + (loss - .320) / .025 * loss_width, y, color, 6 if chosen else 4.5)
        plot.text(575, y + 5, f"{loss:.4f}", 14, color, bold=chosen, anchor="end")
        plot.rect(recall_x, y - 5, positive_recall / 20 * recall_width, 10, color)
        plot.text(931, y + 5, f"{positive_recall:.2f}%", 14, color, bold=chosen, anchor="end")
    plot.text(34, 459, "Model 3 had the lowest observed validation BCE. Model 7 had the highest positive recall.", 14, MUTED)
    plot.save("model-comparison.svg")


def learning_curves():
    history = RESULTS["final_training_history"]
    train, validation = history["loss"], history["val_loss"]
    plot = Chart(960, 430, "Learning curves for the final model", "Training and validation binary cross-entropy for the recorded 80-epoch SGD final run.")
    plot.text(34, 44, "Final model learning curves", 27, bold=True)
    plot.text(34, 70, "SGD · batch size 8 · 80 epochs · binary cross-entropy", 15, MUTED)
    plot.line(675, 44, 701, 44, BLUE, 3)
    plot.text(709, 49, "Training", 13)
    plot.line(804, 44, 830, 44, ORANGE, 3)
    plot.text(838, 49, "Validation", 13)
    left, top, width, height = 82, 105, 827, 245
    lower = int(min(train + validation) * 100) / 100
    upper = (int(max(train + validation) * 100) + 1) / 100
    if lower == upper:
        upper += .01

    def x_pos(epoch):
        return left + (epoch - 1) / (len(train) - 1) * width

    def y_pos(value):
        return top + (upper - value) / (upper - lower) * height

    for step in range(round(lower * 100), round(upper * 100) + 1):
        value = step / 100
        y = y_pos(value)
        plot.line(left, y, left + width, y)
        plot.text(left - 12, y + 4, f"{value:.2f}", 12, MUTED, anchor="end")
    for epoch in (1, 10, 20, 30, 40, 50, 60, 70, 80):
        x = x_pos(epoch)
        plot.line(x, top, x, top + height)
        plot.text(x, top + height + 24, epoch, 12, MUTED, anchor="middle")
    plot.polyline([(x_pos(i), y_pos(v)) for i, v in enumerate(train, 1)], BLUE)
    plot.polyline([(x_pos(i), y_pos(v)) for i, v in enumerate(validation, 1)], ORANGE)
    plot.text(left + width / 2, 403, "Epoch", 14, MUTED, anchor="middle")
    plot.text(34, 93, "BCE", 12, MUTED)
    plot.save("learning-curves.svg")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    test_performance()
    architecture_comparison()
    learning_curves()
