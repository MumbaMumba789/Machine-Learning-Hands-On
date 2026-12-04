
import os

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_classification

# 1. Generate dataset
print("\n===== STEP 1: GENERATING DATASET =====")

X, y = make_classification(
    n_samples=1000,
    n_features=20,
    n_informative=15,
    n_redundant=5,
    random_state=42
)

print("Dataset generated successfully!")
print("Features shape:", X.shape)
print("Target shape:", y.shape)
print("Number of samples:", len(X))
print("Number of features:", X.shape[1])

# 2. Split dataset
print("\n===== STEP 2: SPLITTING DATASET =====")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

X_train, X_valid, y_train, y_valid = train_test_split(
    X_train, y_train, test_size=0.25, random_state=42
)

print("Dataset split completed!")
print("Training samples:", X_train.shape[0])
print("Validation samples:", X_valid.shape[0])
print("Testing samples:", X_test.shape[0])

# 3. Feature scaling
print("\n===== STEP 3: FEATURE SCALING =====")

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_valid = scaler.transform(X_valid)
X_test = scaler.transform(X_test)

print("Feature scaling completed!")
print("Training data shape:", X_train.shape)
print("Validation data shape:", X_valid.shape)
print("Testing data shape:", X_test.shape)

# 4. Build and train model
def train_keras_model(
    epochs, x_train, y_train,
    x_valid, y_valid,
    x_test, y_test, learning_rate
):

    print("\n===== STEP 4: BUILDING NEURAL NETWORK =====")

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(x_train.shape[1],)),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])

    print("Neural network created!")
    print("Input features:", x_train.shape[1])
    print("Hidden layer 1: 64 neurons (ReLU)")
    print("Hidden layer 2: 32 neurons (ReLU)")
    print("Output layer: 1 neuron (Sigmoid)")

    print("\n===== STEP 5: COMPILING MODEL =====")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    print("Model compiled successfully!")
    print("Optimizer: Adam")
    print("Learning rate:", learning_rate)
    print("Loss function: Binary Crossentropy")
    print("Evaluation metric: Accuracy")

    print("\n===== STEP 6: CONFIGURING EARLY STOPPING =====")

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    )

    print("Early stopping configured!")
    print("Monitoring: Validation loss")
    print("Patience: 5 epochs")
    print("Best weights will be restored.")

    print("\n===== STEP 7: TRAINING MODEL =====")

    history = model.fit(
        x_train, y_train,
        validation_data=(x_valid, y_valid),
        epochs=epochs,
        batch_size=32,
        callbacks=[early_stopping],
        verbose=1
    )

    print("\nModel training completed!")
    print("Epochs completed:", len(history.history['loss']))
    print("Final training accuracy:",
          history.history['accuracy'][-1])
    print("Final validation accuracy:",
          history.history['val_accuracy'][-1])

    print("\n===== STEP 8: EVALUATING MODEL =====")

    test_loss, test_accuracy = model.evaluate(
        x_test, y_test, verbose=0
    )

    print("Testing completed!")
    print("Test Loss:", round(test_loss, 4))
    print("Test Accuracy:", round(test_accuracy, 4))
    print("Test Accuracy (%):", round(test_accuracy * 100, 2), "%")

    return model, history


# 5. Plot training history
def plot_training_history(history):

    print("\n===== STEP 9: PLOTTING TRAINING HISTORY =====")

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.show()

    print("Training history plotted successfully!")


# 6. Run the entire workflow
print("\n===== STARTING MACHINE LEARNING WORKFLOW =====")

model, history = train_keras_model(
    epochs=50,
    x_train=X_train,
    y_train=y_train,
    x_valid=X_valid,
    y_valid=y_valid,
    x_test=X_test,
    y_test=y_test,
    learning_rate=0.001
)

plot_training_history(history)

print("\n===== MACHINE LEARNING WORKFLOW COMPLETED =====")
