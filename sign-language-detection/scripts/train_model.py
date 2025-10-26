"""
Model Training Script for Sign Language Detection
Trains a CNN model on collected landmark data
"""

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import os

class SignLanguageTrainer:
    def __init__(self):
        self.model = None
        self.label_encoder = LabelEncoder()
        self.history = None
        
        # Create models directory
        os.makedirs('models', exist_ok=True)
        
    def load_data(self, filepath='data/landmarks.csv'):
        """Load and preprocess data"""
        print("Loading data...")
        
        # Read CSV
        df = pd.read_csv(filepath)
        print(f"✓ Loaded {len(df)} samples")
        
        # Separate features and labels
        X = df.iloc[:, 1:].values  # All columns except label
        y = df.iloc[:, 0].values   # Label column
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Convert to categorical
        y_categorical = keras.utils.to_categorical(y_encoded)
        
        print(f"✓ Features shape: {X.shape}")
        print(f"✓ Labels shape: {y_categorical.shape}")
        print(f"✓ Number of classes: {len(self.label_encoder.classes_)}")
        
        return X, y_categorical
    
    def build_model(self, input_shape, num_classes):
        """Build CNN model architecture"""
        print("\nBuilding model...")
        
        model = keras.Sequential([
            # Input layer
            keras.layers.Input(shape=(input_shape,)),
            
            # First dense block
            keras.layers.Dense(128, activation='relu', name='dense1'),
            keras.layers.BatchNormalization(),
            keras.layers.Dropout(0.3),
            
            # Second dense block
            keras.layers.Dense(64, activation='relu', name='dense2'),
            keras.layers.BatchNormalization(),
            keras.layers.Dropout(0.3),
            
            # Third dense block
            keras.layers.Dense(32, activation='relu', name='dense3'),
            keras.layers.BatchNormalization(),
            keras.layers.Dropout(0.2),
            
            # Output layer
            keras.layers.Dense(num_classes, activation='softmax', name='output')
        ])
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("✓ Model built successfully")
        model.summary()
        
        return model
    
    def train(self, X, y, epochs=50, batch_size=32, validation_split=0.2):
        """Train the model"""
        print("\nStarting training...")
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=validation_split, random_state=42, stratify=y
        )
        
        print(f"✓ Training samples: {len(X_train)}")
        print(f"✓ Validation samples: {len(X_val)}")
        
        # Build model
        self.model = self.build_model(X.shape[1], y.shape[1])
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=0.00001
            )
        ]
        
        # Train model
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluate
        train_loss, train_acc = self.model.evaluate(X_train, y_train, verbose=0)
        val_loss, val_acc = self.model.evaluate(X_val, y_val, verbose=0)
        
        print("\n" + "=" * 60)
        print("TRAINING RESULTS")
        print("=" * 60)
        print(f"Training Accuracy: {train_acc*100:.2f}%")
        print(f"Validation Accuracy: {val_acc*100:.2f}%")
        print(f"Training Loss: {train_loss:.4f}")
        print(f"Validation Loss: {val_loss:.4f}")
        print("=" * 60)
        
    def save_model(self, filepath='models/sign_language_model.h5'):
        """Save trained model"""
        self.model.save(filepath)
        
        # Save label encoder classes
        np.save('models/label_classes.npy', self.label_encoder.classes_)
        
        print(f"\n✓ Model saved to {filepath}")
        print(f"✓ Label classes saved to models/label_classes.npy")
    
    def plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            print("No training history available!")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Accuracy plot
        ax1.plot(self.history.history['accuracy'], label='Training Accuracy')
        ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Loss plot
        ax2.plot(self.history.history['loss'], label='Training Loss')
        ax2.plot(self.history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('models/training_history.png', dpi=300, bbox_inches='tight')
        print("✓ Training history plot saved to models/training_history.png")
        plt.show()

if __name__ == "__main__":
    # Initialize trainer
    trainer = SignLanguageTrainer()
    
    # Load data
    X, y = trainer.load_data()
    
    # Train model
    trainer.train(X, y, epochs=50, batch_size=32)
    
    # Save model
    trainer.save_model()
    
    # Plot results
    trainer.plot_training_history()
    
    print("\n✓ Training complete!")
