
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Load extracted features
data = np.load("deep_learning_features.npz")

X = data["X"]
y = data["y"]

encoder = LabelEncoder()
y = encoder.fit_transform(y)
y = to_categorical(y)

X = X.reshape(X.shape[0], X.shape[1], 1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = Sequential([
    Conv1D(64, 3, activation="relu", input_shape=X_train.shape[1:]),
    MaxPooling1D(2),
    LSTM(64),
    Dropout(0.3),
    Dense(64, activation="relu"),
    Dense(y.shape[1], activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    X_train, y_train,
    epochs=30,
    batch_size=32,
    validation_split=0.2
)

loss, accuracy = model.evaluate(X_test, y_test)
print("CNN-LSTM Accuracy:", accuracy)

model.save("cnn_lstm_model.keras")
