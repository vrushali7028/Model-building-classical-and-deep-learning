
import pandas as pd
import matplotlib.pyplot as plt

def compare_models(results):

    df = pd.DataFrame(results)

    print("\nModel Performance Comparison:")
    print(df.to_string(index=False))

    df.to_csv(
        "results/classification_report.csv",
        index=False
    )

    plt.figure(figsize=(10, 6))

    plt.bar(
        df["Model"],
        df["Accuracy"],
        color=["blue", "green", "orange", "red"]
    )

    plt.title("Speech Emotion Recognition Model Comparison")
    plt.xlabel("Models")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)

    plt.tight_layout()

    plt.savefig("results/accuracy_comparison.png")
    plt.show()
    plt.close()

    print("\nBest Model:")
    print(df.loc[df["Accuracy"].idxmax(), "Model"])
