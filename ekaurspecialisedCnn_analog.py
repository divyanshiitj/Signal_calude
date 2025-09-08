import numpy as np
import os
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.metrics import confusion_matrix
import json

# Import the dataset loader
from enhanced_dataset_generator import load_enhanced_dataset

# Set seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

class SignalAwareDataset(Dataset):
    """Dataset class that loads enhanced datasets with signal type information"""
    def __init__(self, spectrogram_paths, labels, signal_types, sample_types, transform=None):
        self.spectrogram_paths = spectrogram_paths
        self.labels = labels
        self.signal_types = signal_types
        self.sample_types = sample_types
        self.transform = transform
        
    def __len__(self):
        return len(self.spectrogram_paths)
    
    def __getitem__(self, idx):
        # Load spectrogram
        spectrogram = np.load(self.spectrogram_paths[idx])
        spectrogram = torch.tensor(spectrogram, dtype=torch.float32).unsqueeze(0)
        
        if self.transform:
            spectrogram = self.transform(spectrogram)
        
        # Main family classification label
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        
        # Signal type characteristics
        signal_type = torch.tensor(self.signal_types[idx], dtype=torch.float32)
        
        # Sample type (positive vs null)
        sample_type = torch.tensor(self.sample_types[idx], dtype=torch.float32)
        
        return spectrogram, label, signal_type, sample_type


class SignalAwareSpecialistCNN(nn.Module):
    """Enhanced CNN specialist with signal-type awareness"""
    def __init__(self, num_classes, signal_type_dim=7, dropout_rate=0.5):
        super().__init__()
        
        # Feature extraction layers
        self.feature_extractor = nn.Sequential(
            # Block 1: Initial feature extraction
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.1),

            # Block 2: Mid-level features
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.2),

            # Block 3: High-level features
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.3),
            
            # Block 4: Deep features
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.4)
        )

        # Global average pooling
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Main classifier for target family classes
        self.classifier = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout_rate),
            
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout_rate * 0.8),
            
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(128),
            nn.Dropout(dropout_rate * 0.6),
            
            nn.Linear(128, num_classes)
        )
        
        # Null detector (is this relevant to target family?)
        self.null_detector = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(128),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(128, 1)  # Binary output for null detection
        )
        
        # Signal type classifier (auxiliary task for signal characteristics)
        self.signal_type_classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(128),
            nn.Dropout(dropout_rate * 0.3),
            nn.Linear(128, signal_type_dim)  # Multi-hot for signal characteristics
        )

    def forward(self, x):
        # Extract features
        features = self.feature_extractor(x)
        pooled_features = self.global_avg_pool(features)
        flattened = torch.flatten(pooled_features, 1)
        
        # Three outputs
        class_logits = self.classifier(flattened)        # Target family classification
        null_logits = self.null_detector(flattened)      # Relevance detection  
        signal_type_logits = self.signal_type_classifier(flattened)  # Signal characteristics
        
        return class_logits, null_logits, signal_type_logits


class SignalAwareSpecialistTrainer:
    """Trainer class for signal-aware specialist CNN"""
    
    def __init__(self, target_family, dataset_dir='enhanced_datasets'):
        self.target_family = target_family
        self.dataset_dir = dataset_dir
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"Initializing signal-aware trainer for {target_family}")
        print(f"Using device: {self.device}")
    
    def load_dataset(self):
        """Load the enhanced dataset with signal type information"""
        family_dataset_dir = os.path.join(self.dataset_dir, f"{self.target_family}_enhanced")
        
        if not os.path.exists(family_dataset_dir):
            raise FileNotFoundError(f"Enhanced dataset not found: {family_dataset_dir}")
        
        print(f"Loading enhanced dataset from: {family_dataset_dir}")
        
        # Load dataset using the enhanced loader
        spectrogram_paths, labels, signal_types, sample_types, metadata = load_enhanced_dataset(family_dataset_dir)
        
        print(f"Loaded {len(spectrogram_paths)} samples")
        print(f"Classes: {metadata['num_classes']}")
        print(f"Signal type features: {metadata['signal_type_dim']}")
        print(f"Positive samples: {metadata['positive_samples']}")
        print(f"Null samples: {metadata['null_samples']}")
        
        return spectrogram_paths, labels, signal_types, sample_types, metadata
    
    def create_data_loaders(self, spectrogram_paths, labels, signal_types, sample_types, batch_size=64):
        """Create train, validation, and test data loaders"""
        # Create transform
        transform = transforms.Compose([
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
        
        # Create dataset
        dataset = SignalAwareDataset(
            spectrogram_paths, labels, signal_types, sample_types, transform=transform
        )
        
        # Split dataset
        val_split = 0.2
        test_split = 0.2
        val_size = int(len(dataset) * val_split)
        test_size = int(len(dataset) * test_split)
        train_size = len(dataset) - val_size - test_size
        
        train_dataset, val_dataset, test_dataset = random_split(
            dataset, [train_size, val_size, test_size]
        )
        
        # Create dataloaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        print(f"Dataset splits - Train: {train_size}, Val: {val_size}, Test: {test_size}")
        
        return train_loader, val_loader, test_loader
    
    def train(self, num_epochs=100, learning_rate=0.0001, weight_decay=0.00001):
        """Train the signal-aware specialist CNN"""
        
        # Load dataset
        spectrogram_paths, labels, signal_types, sample_types, metadata = self.load_dataset()
        num_classes = metadata['num_classes']
        signal_type_dim = metadata['signal_type_dim']
        
        # Create data loaders
        train_loader, val_loader, test_loader = self.create_data_loaders(
            spectrogram_paths, labels, signal_types, sample_types
        )
        
        # Initialize model
        model = SignalAwareSpecialistCNN(
            num_classes=num_classes, 
            signal_type_dim=signal_type_dim
        ).to(self.device)
        
        # Loss functions
        class_criterion = nn.BCEWithLogitsLoss()      # For main classification
        null_criterion = nn.BCEWithLogitsLoss()       # For null detection
        signal_type_criterion = nn.BCEWithLogitsLoss() # For signal type classification
        
        # Optimizer
        optimizer = torch.optim.Adam(
            model.parameters(), 
            lr=learning_rate, 
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.8, patience=10
        )
        
        print(f"Training {self.target_family} signal-aware specialist...")
        print(f"Model: {num_classes} classes, {signal_type_dim} signal type features")
        
        best_val_acc = 0.0
        best_epoch = 0
        
        for epoch in range(num_epochs):
            # Training phase
            model.train()
            train_loss = 0.0
            train_class_loss = 0.0
            train_null_loss = 0.0
            train_signal_type_loss = 0.0
            
            for batch_idx, (inputs, labels_batch, signal_types_batch, sample_types_batch) in enumerate(train_loader):
                inputs = inputs.to(self.device)
                labels_batch = labels_batch.to(self.device)
                signal_types_batch = signal_types_batch.to(self.device)
                sample_types_batch = sample_types_batch.to(self.device)
                
                # Create null detection labels (1 if any class is active, 0 if all zeros)
                null_labels = (labels_batch.sum(dim=1) > 0).float().unsqueeze(1)
                
                optimizer.zero_grad()
                
                class_logits, null_logits, signal_type_logits = model(inputs)
                
                # Calculate losses
                class_loss = class_criterion(class_logits, labels_batch)
                null_loss = null_criterion(null_logits, null_labels)
                signal_type_loss = signal_type_criterion(signal_type_logits, signal_types_batch)
                
                # Combined loss with weighting
                # Signal type loss gets lower weight as it's auxiliary
                total_loss = class_loss + 0.5 * null_loss + 0.2 * signal_type_loss
                
                total_loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                optimizer.step()
                
                train_loss += total_loss.item()
                train_class_loss += class_loss.item()
                train_null_loss += null_loss.item()
                train_signal_type_loss += signal_type_loss.item()
            
            avg_train_loss = train_loss / len(train_loader)
            avg_train_class_loss = train_class_loss / len(train_loader)
            avg_train_null_loss = train_null_loss / len(train_loader)
            avg_train_signal_type_loss = train_signal_type_loss / len(train_loader)
            
            # Validation phase
            model.eval()
            val_loss = 0.0
            val_class_loss = 0.0
            val_null_loss = 0.0
            val_signal_type_loss = 0.0
            correct_class = 0
            correct_null = 0
            correct_signal_type = 0
            total_predictions = 0
            
            with torch.no_grad():
                for inputs, labels_batch, signal_types_batch, sample_types_batch in val_loader:
                    inputs = inputs.to(self.device)
                    labels_batch = labels_batch.to(self.device)
                    signal_types_batch = signal_types_batch.to(self.device)
                    sample_types_batch = sample_types_batch.to(self.device)
                    
                    null_labels = (labels_batch.sum(dim=1) > 0).float().unsqueeze(1)
                    
                    class_logits, null_logits, signal_type_logits = model(inputs)
                    
                    # Calculate losses
                    class_loss = class_criterion(class_logits, labels_batch)
                    null_loss = null_criterion(null_logits, null_labels)
                    signal_type_loss = signal_type_criterion(signal_type_logits, signal_types_batch)
                    total_loss = class_loss + 0.5 * null_loss + 0.2 * signal_type_loss
                    
                    val_loss += total_loss.item()
                    val_class_loss += class_loss.item()
                    val_null_loss += null_loss.item()
                    val_signal_type_loss += signal_type_loss.item()
                    
                    # Calculate accuracies
                    class_probs = torch.sigmoid(class_logits)
                    class_predicted = (class_probs > 0.5).float()
                    
                    null_probs = torch.sigmoid(null_logits)
                    null_predicted = (null_probs > 0.5).float()
                    
                    signal_type_probs = torch.sigmoid(signal_type_logits)
                    signal_type_predicted = (signal_type_probs > 0.5).float()
                    
                    # Accuracies
                    total_predictions += labels_batch.numel()
                    correct_class += (class_predicted == labels_batch).sum().item()
                    correct_null += (null_predicted == null_labels).sum().item()
                    correct_signal_type += (signal_type_predicted == signal_types_batch).sum().item()
            
            avg_val_loss = val_loss / len(val_loader)
            avg_val_class_loss = val_class_loss / len(val_loader)
            avg_val_null_loss = val_null_loss / len(val_loader)
            avg_val_signal_type_loss = val_signal_type_loss / len(val_loader)
            
            val_class_accuracy = 100 * correct_class / total_predictions
            val_null_accuracy = 100 * correct_null / len(val_loader.dataset)
            val_signal_type_accuracy = 100 * correct_signal_type / (len(val_loader.dataset) * signal_type_dim)
            
            # Combined accuracy metric (weighted)
            combined_accuracy = (0.6 * val_class_accuracy + 0.3 * val_null_accuracy + 0.1 * val_signal_type_accuracy)
            
            # Update learning rate
            scheduler.step(combined_accuracy)
            
            # Save best model
            if combined_accuracy > best_val_acc:
                best_val_acc = combined_accuracy
                best_epoch = epoch
                
                os.makedirs("specialist_analog_checkpoints_new", exist_ok=True)
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'epoch': epoch,
                    'val_accuracy': combined_accuracy,
                    'val_class_accuracy': val_class_accuracy,
                    'val_null_accuracy': val_null_accuracy,
                    'val_signal_type_accuracy': val_signal_type_accuracy,
                    'num_classes': num_classes,
                    'signal_type_dim': signal_type_dim,
                    'target_family': self.target_family,
                }, f"specialist_analog_checkpoints_new/{self.target_family}_signal_aware_specialist_analog_best.pth")
            
            # Print progress
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}]")
                print(f"  Train Loss: {avg_train_loss:.4f} (Class: {avg_train_class_loss:.4f}, "
                      f"Null: {avg_train_null_loss:.4f}, Signal: {avg_train_signal_type_loss:.4f})")
                print(f"  Val Loss: {avg_val_loss:.4f} (Class: {avg_val_class_loss:.4f}, "
                      f"Null: {avg_val_null_loss:.4f}, Signal: {avg_val_signal_type_loss:.4f})")
                print(f"  Val Accuracy: Class {val_class_accuracy:.2f}%, Null {val_null_accuracy:.2f}%, "
                      f"Signal {val_signal_type_accuracy:.2f}%, Combined {combined_accuracy:.2f}%")
                print(f"  Best Combined: {best_val_acc:.2f}% (Epoch {best_epoch+1})")
                print()
        
        print(f"Training completed!")
        print(f"Best combined validation accuracy: {best_val_acc:.2f}% at epoch {best_epoch+1}")
        
        # Test phase
        self.test_model(test_loader, f"specialist_analog_checkpoints_new/{self.target_family}_signal_aware_specialist_analog_best.pth")
        
        return model, best_val_acc
    
    def test_model(self, test_loader, checkpoint_path):
        """Test the trained model with confusion matrix for target family only"""
        print(f"\nTesting {self.target_family} signal-aware specialist...")
        
        # Load best model
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        num_classes = checkpoint['num_classes']
        signal_type_dim = checkpoint['signal_type_dim']
        
        model = SignalAwareSpecialistCNN(
            num_classes=num_classes, 
            signal_type_dim=signal_type_dim
        ).to(self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        # Test metrics
        all_class_labels = []
        all_class_preds = []
        all_class_probs = []
        
        with torch.no_grad():
            for inputs, labels_batch, signal_types_batch, sample_types_batch in test_loader:
                inputs = inputs.to(self.device)
                labels_batch = labels_batch.to(self.device)
                
                class_logits, null_logits, signal_type_logits = model(inputs)
                
                class_probs = torch.sigmoid(class_logits)
                class_predicted = (class_probs > 0.5).float()
                
                # Store results for target family classification only
                all_class_labels.append(labels_batch.cpu().numpy())
                all_class_preds.append(class_predicted.cpu().numpy())
                all_class_probs.append(class_probs.cpu().numpy())
        
        # Concatenate all results
        all_class_labels = np.vstack(all_class_labels)
        all_class_preds = np.vstack(all_class_preds)
        all_class_probs = np.vstack(all_class_probs)
        
        # Calculate accuracy for target family classification
        class_accuracy = np.mean(all_class_preds == all_class_labels) * 100
        
        print(f"Final Test Results:")
        print(f"  {self.target_family.capitalize()} Family Classification Accuracy: {class_accuracy:.2f}%")
        
        # Save results with confusion matrix
        results_dir = f"specialist_results_analog_new/{self.target_family}_signal_aware"
        os.makedirs(results_dir, exist_ok=True)

        
        # Generate confusion matrix and accuracy analysis
        self.generate_confusion_matrix_analysis(
            all_class_labels, all_class_preds, all_class_probs,
            results_dir, num_classes
        )
        
        print(f"Test results saved to: {results_dir}")
        
        return {'class_accuracy': class_accuracy}
    
    def generate_confusion_matrix_analysis(self, class_labels, class_preds, class_probs, results_dir, num_classes):
        """Generate confusion matrix analysis for target family only"""
        
        # Convert multi-label to single-label for confusion matrix
        # Find the class with highest probability for each sample
        pred_class_indices = np.argmax(class_probs, axis=1)
        true_class_indices = np.argmax(class_labels, axis=1)
        
        # Generate confusion matrix
        cm = confusion_matrix(true_class_indices, pred_class_indices, labels=range(num_classes))
        
        # Calculate per-class accuracy
        per_class_accuracy = np.diag(cm) / np.sum(cm, axis=1) * 100
        
        # Save confusion matrix
        cm_path = os.path.join(results_dir, f"{self.target_family}_confusion_matrix.csv")
        np.savetxt(cm_path, cm, delimiter=',', fmt='%d', 
                   header=f"Confusion Matrix for {self.target_family.capitalize()} Family")
        
        # Save detailed accuracy analysis
        accuracy_path = os.path.join(results_dir, f"{self.target_family}_accuracy_analysis.csv")
        with open(accuracy_path, "w") as f:
            f.write("Class_Index,True_Positives,Total_Samples,Accuracy_Percent\n")
            
            for class_idx in range(num_classes):
                tp = cm[class_idx, class_idx]
                total = np.sum(cm[class_idx, :])
                accuracy = per_class_accuracy[class_idx] if total > 0 else 0.0
                
                f.write(f"Class_{class_idx},{tp},{total},{accuracy:.2f}\n")
        
        # Print confusion matrix summary
        print(f"\nConfusion Matrix for {self.target_family.capitalize()} Family:")
        print("True\\Predicted", end="")
        for i in range(num_classes):
            print(f"\tClass_{i}", end="")
        print()
        
        for i in range(num_classes):
            print(f"Class_{i}\t", end="")
            for j in range(num_classes):
                print(f"{cm[i,j]}\t", end="")
            print(f"| Acc: {per_class_accuracy[i]:.1f}%")
        
        # Overall accuracy
        overall_accuracy = np.trace(cm) / np.sum(cm) * 100
        print(f"\nOverall Accuracy: {overall_accuracy:.2f}%")
        
        print(f"Confusion matrix saved to: {cm_path}")
        print(f"Per-class accuracy saved to: {accuracy_path}")


if __name__ == "__main__":
    # Example usage
    target_family = "analog"  
    
    try:
        trainer = SignalAwareSpecialistTrainer(target_family)
        
        print(f"Training signal-aware specialist for {target_family}...")
        model, best_accuracy = trainer.train(num_epochs=50, learning_rate=0.0001)
        
        print(f"Training completed with best accuracy: {best_accuracy:.2f}%")
        
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()