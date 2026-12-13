
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def main():
    print("Speech Emotion Recognition Project")
    print("Project location:", ROOT)
    print("Four models:")
    print("1. SVM")
    print("2. Random Forest")
    print("3. 1D-CNN")
    print("4. CNN-LSTM")

if __name__ == "__main__":
    main()
