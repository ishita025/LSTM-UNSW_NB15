# model.py
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from preprocess_custom import load_dataset, clean_data, normalize_data, split_data, balance_data
import numpy as np


def create_lstm_model(input_shape, num_classes):
    """Create an LSTM model for intrusion detection."""
    model = Sequential()

    # LSTM Layer 1
    model.add(LSTM(128, input_shape=input_shape, return_sequences=True))
    model.add(Dropout(0.2))

    # LSTM Layer 2
    model.add(LSTM(64, return_sequences=False))
    model.add(Dropout(0.2))

    # Dense Layer
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.2))

    # Output Layer
    model.add(Dense(num_classes, activation='softmax'))  # Multi-class classification

    model.compile(
        loss='categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )

    return model


def train_model(model, X_train, y_train, X_val, y_val, epochs=50, batch_size=32):
    """Train the LSTM model."""
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=1
    )
    return history


if __name__ == "__main__":
    file_path = "data/UNSW_NB15_training-set.csv"
    target_column = "label"  # UNSW target column

    # Load and preprocess dataset
    df = load_dataset(file_path)
    df = clean_data(df)

    numerical_columns = [
        'dur','spkts','dpkts','sbytes','dbytes','rate','sttl','dttl',
        'sload','dload','sloss','dloss','sinpkt','dinpkt','sjit','djit',
        'swin','stcpb','dtcpb','dwin','tcprtt','synack','ackdat','smean',
        'dmean','trans_depth','response_body_len','ct_srv_src','ct_state_ttl',
        'ct_dst_ltm','ct_src_dport_ltm','ct_dst_sport_ltm','ct_dst_src_ltm'
    ]
    df = normalize_data(df, numerical_columns)

    # Split dataset
    X_train, X_val, y_train, y_val = split_data(df, target_column)

    # Handle class imbalance
    X_train, y_train = balance_data(X_train, y_train)

    # Encode target labels
    le = LabelEncoder()
    y_train = le.fit_transform(y_train)
    y_val = le.transform(y_val)

    num_classes = len(le.classes_)
    y_train = to_categorical(y_train, num_classes)
    y_val = to_categorical(y_val, num_classes)

    # Drop non-numeric or ID columns
    drop_cols = ['id', 'attack_cat']  # UNSW-specific columns to drop
    X_train = X_train.drop(columns=drop_cols, errors="ignore")
    X_val = X_val.drop(columns=drop_cols, errors="ignore")

    # Reshape for LSTM: (samples, timesteps, features)
    X_train = X_train.values.reshape((X_train.shape[0], 1, X_train.shape[1]))
    X_val = X_val.values.reshape((X_val.shape[0], 1, X_val.shape[1]))

    input_shape = (X_train.shape[1], X_train.shape[2])

    # Create and train model
    model = create_lstm_model(input_shape, num_classes)
    model.summary()

    train_model(model, X_train, y_train, X_val, y_val, epochs=20, batch_size=64)
