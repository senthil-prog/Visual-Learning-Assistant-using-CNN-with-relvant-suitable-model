import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import cv2
import os
from datetime import datetime

class VisualLearningCNN:
    def __init__(self, input_shape=(224, 224, 3), num_classes=10):
        """
        Visual Learning Assistant using CNN
        
        Args:
            input_shape: Shape of input images (height, width, channels)
            num_classes: Number of classes for classification
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        self.history = None
        
    def build_model(self):
        """Build CNN model architecture optimized for visual learning"""
        model = keras.Sequential([
            # First Convolutional Block
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=self.input_shape),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Second Convolutional Block
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Third Convolutional Block
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Fourth Convolutional Block
            layers.Conv2D(256, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Global Average Pooling instead of Flatten (reduces overfitting)
            layers.GlobalAveragePooling2D(),
            
            # Dense Layers
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            # Output Layer
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def create_sample_data(self, num_samples=1000):
        """Create sample data for demonstration"""
        print("Creating sample data for demonstration...")
        
        # Generate synthetic image data
        X = np.random.rand(num_samples, *self.input_shape)
        y = np.random.randint(0, self.num_classes, num_samples)
        
        return train_test_split(X, y, test_size=0.2, random_state=42)
    
    def train_model(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=32):
        """Train the CNN model"""
        if self.model is None:
            self.build_model()
        
        # Callbacks for better training
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss', 
                patience=10, 
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss', 
                factor=0.2, 
                patience=5, 
                min_lr=0.0001
            )
        ]
        
        print(f"Training model for {epochs} epochs...")
        print(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")
        
        # Train the model
        self.history = self.model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history
    
    def plot_training_history(self, save_plots=True):
        """Plot training history with accuracy, validation, gain and loss"""
        if self.history is None:
            print("No training history available. Train the model first.")
            return
        
        # Set up the plotting style
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Visual Learning CNN - Training Performance', fontsize=16, fontweight='bold')
        
        # Plot 1: Training & Validation Accuracy
        axes[0, 0].plot(self.history.history['accuracy'], 'b-', label='Training Accuracy', linewidth=2)
        axes[0, 0].plot(self.history.history['val_accuracy'], 'r-', label='Validation Accuracy', linewidth=2)
        axes[0, 0].set_title('Model Accuracy', fontweight='bold')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Training & Validation Loss
        axes[0, 1].plot(self.history.history['loss'], 'b-', label='Training Loss', linewidth=2)
        axes[0, 1].plot(self.history.history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
        axes[0, 1].set_title('Model Loss', fontweight='bold')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Learning Gain (Accuracy Improvement)
        train_acc = np.array(self.history.history['accuracy'])
        val_acc = np.array(self.history.history['val_accuracy'])
        train_gain = np.diff(train_acc)
        val_gain = np.diff(val_acc)
        
        epochs_gain = range(1, len(train_gain) + 1)
        axes[1, 0].plot(epochs_gain, train_gain, 'g-', label='Training Gain', linewidth=2)
        axes[1, 0].plot(epochs_gain, val_gain, 'orange', label='Validation Gain', linewidth=2)
        axes[1, 0].axhline(y=0, color='k', linestyle='--', alpha=0.5)
        axes[1, 0].set_title('Learning Gain (Accuracy Change)', fontweight='bold')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Accuracy Change')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Model Performance Summary
        final_train_acc = self.history.history['accuracy'][-1]
        final_val_acc = self.history.history['val_accuracy'][-1]
        final_train_loss = self.history.history['loss'][-1]
        final_val_loss = self.history.history['val_loss'][-1]
        
        metrics = ['Train Acc', 'Val Acc', 'Train Loss', 'Val Loss']
        values = [final_train_acc, final_val_acc, final_train_loss, final_val_loss]
        colors = ['skyblue', 'lightcoral', 'lightgreen', 'lightsalmon']
        
        bars = axes[1, 1].bar(metrics, values, color=colors, alpha=0.7)
        axes[1, 1].set_title('Final Model Performance', fontweight='bold')
        axes[1, 1].set_ylabel('Value')
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            axes[1, 1].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        
        if save_plots:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f'cnn_training_results_{timestamp}.png'
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"Training plots saved as: {filename}")
        
        plt.show()
        
        # Print summary statistics
        self.print_training_summary()
    
    def print_training_summary(self):
        """Print detailed training summary"""
        if self.history is None:
            return
        
        print("\n" + "="*50)
        print("VISUAL LEARNING CNN - TRAINING SUMMARY")
        print("="*50)
        
        final_train_acc = self.history.history['accuracy'][-1]
        final_val_acc = self.history.history['val_accuracy'][-1]
        final_train_loss = self.history.history['loss'][-1]
        final_val_loss = self.history.history['val_loss'][-1]
        
        best_val_acc = max(self.history.history['val_accuracy'])
        best_val_epoch = self.history.history['val_accuracy'].index(best_val_acc) + 1
        
        print(f"Training completed after {len(self.history.history['accuracy'])} epochs")
        print(f"Best validation accuracy: {best_val_acc:.4f} (Epoch {best_val_epoch})")
        print(f"Final training accuracy: {final_train_acc:.4f}")
        print(f"Final validation accuracy: {final_val_acc:.4f}")
        print(f"Final training loss: {final_train_loss:.4f}")
        print(f"Final validation loss: {final_val_loss:.4f}")
        
        # Overfitting check
        acc_diff = final_train_acc - final_val_acc
        if acc_diff > 0.1:
            print(f"⚠️  Potential overfitting detected (accuracy gap: {acc_diff:.3f})")
        else:
            print(f"✅ Good generalization (accuracy gap: {acc_diff:.3f})")
        
        print("="*50)
    
    def model_summary(self):
        """Print model architecture summary"""
        if self.model is None:
            self.build_model()
        
        print("\nMODEL ARCHITECTURE SUMMARY")
        print("-" * 40)
        self.model.summary()
        
        # Count parameters
        total_params = self.model.count_params()
        print(f"\nTotal trainable parameters: {total_params:,}")

def main():
    """Main function to demonstrate the Visual Learning CNN Assistant"""
    print("🎨 Visual Learning CNN Assistant")
    print("=" * 50)
    
    # Initialize the CNN assistant
    cnn_assistant = VisualLearningCNN(input_shape=(224, 224, 3), num_classes=10)
    
    # Build and show model architecture
    model = cnn_assistant.build_model()
    cnn_assistant.model_summary()
    
    # Create sample data (replace with your actual dataset)
    X_train, X_val, y_train, y_val = cnn_assistant.create_sample_data(num_samples=1000)
    
    print(f"\nDataset Info:")
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples")
    print(f"Image shape: {X_train.shape[1:]}")
    print(f"Number of classes: {cnn_assistant.num_classes}")
    
    # Train the model
    history = cnn_assistant.train_model(
        X_train, y_train, X_val, y_val, 
        epochs=30, batch_size=32
    )
    
    # Plot training results
    cnn_assistant.plot_training_history(save_plots=True)

if __name__ == "__main__":
    # Check if required packages are available
    try:
        import tensorflow as tf
        import matplotlib.pyplot as plt
        import seaborn as sns
        print(f"TensorFlow version: {tf.__version__}")
        main()
    except ImportError as e:
        print(f"Missing required package: {e}")
        print("\nTo install required packages, run:")
        print("pip install tensorflow matplotlib seaborn scikit-learn opencv-python")