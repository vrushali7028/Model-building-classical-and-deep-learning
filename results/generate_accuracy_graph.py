
import pandas as pd
import matplotlib.pyplot as plt
import os

os.makedirs("results", exist_ok=True)

# Load actual model results
df = pd.read_csv("results/classification_report.csv")

plt.figure(figsize=(10, 6))

plt.bar(
    df["Model"],
    df["Accuracy"],
    color=["blue", "green", "orange", "red"]
)

plt.title("Speech Emotion Recognition - Model Accuracy")
plt.xlabel("Machine Learning and Deep Learning Models")
plt.ylabel("Accuracy")
plt.ylim(0, 1)

plt.xticks(rotation=15)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/accuracy_comparison.png",
    dpi=300
)

plt.show()

print("Accuracy comparison graph saved successfully!")
