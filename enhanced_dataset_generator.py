import numpy as np
import os
import random
import json
import shutil
from pathlib import Path

from data_augmentation import Y_special

# Set seeds for reproducibility
random.seed(42)
np.random.seed(42)

# Signal type feature definitions
SIGNAL_TYPE_FEATURES = {
    'has_amplitude_modulation': 0,    # AM, DSB, SSB, USB, LSB, VSB
    'has_phase_modulation': 1,        # PSK, QPSK, 8PSK, DPSK
    'has_frequency_modulation': 2,    # FSK, GFSK, MSK, WFM, NFM
    'is_digital': 3,                  # Digital vs analog modulation
    'is_constant_envelope': 4,        # Constant amplitude signals
    'is_qam': 5,                      # QAM family signals
    'is_apsk': 6                      # APSK family signals
}

def get_signal_names_for_family(family_name):
    """
    Get signal names for a given family - you'll need to implement this 
    based on your data structure. This is a placeholder that assumes
    you have signal names stored somewhere.
    """
    # This should return the actual signal names from your dataset
    # For now, creating dummy names based on family
    signal_names_map = {
        'analog': ['AM', 'DSB', 'LSB', 'USB', 'WFM', 'NFM'],
        'phase': ['BPSK', 'QPSK', '8PSK', 'DPSK', 'pi/4-DQPSK'],  
        'qam': ['16QAM', '32QAM', '64QAM', '128QAM', '256QAM'],
        'apsk': ['16APSK', '32APSK', '64APSK', '128APSK']
    }
    
    return signal_names_map.get(family_name, [f'{family_name}_signal_{i}' for i in range(50)])


def create_signal_type_labels(family_name, signal_names):
    """Create signal type labels based on known signal characteristics"""
    
    signal_type_matrix = np.zeros((len(signal_names), len(SIGNAL_TYPE_FEATURES)), dtype=np.float32)
    
    for i, signal_name in enumerate(signal_names):
        signal_lower = signal_name.lower()
        
        # Amplitude modulation signals
        if any(am_type in signal_lower for am_type in ['am', 'dsb', 'ssb', 'usb', 'lsb', 'vsb']):
            signal_type_matrix[i, SIGNAL_TYPE_FEATURES['has_amplitude_modulation']] = 1.0
        
        # Phase modulation signals  
        if any(pm_type in signal_lower for pm_type in ['psk', 'qpsk', '8psk', 'dpsk', 'phase']):
            signal_type_matrix[i, SIGNAL_TYPE_FEATURES['has_phase_modulation']] = 1.0
        
        # Frequency modulation signals
        if any(fm_type in signal_lower for fm_type in ['fsk', 'gfsk', 'msk', 'freq', 'wfm', 'nfm']):
            signal_type_matrix[i, SIGNAL_TYPE_FEATURES['has_frequency_modulation']] = 1.0
        
        # Digital modulation
        if any(dig_type in signal_lower for dig_type in ['psk', 'qam', 'fsk', 'ask', 'apsk']):
            signal_type_matrix[i, SIGNAL_TYPE_FEATURES['is_digital']] = 1.0
        
        # Constant envelope signals
        if any(ce_type in signal_lower for ce_type in ['fsk', 'psk', 'msk', 'gfsk', 'apsk']):
            signal_type_matrix[i, SIGNAL_TYPE_FEATURES['is_constant_envelope']] = 1.0
        
        # QAM family
        if 'qam' in signal_lower or family_name.lower() == 'qam':
            signal_type_matrix[i, SIGNAL_TYPE_FEATURES['is_qam']] = 1.0
            
        # APSK family
        if 'apsk' in signal_lower or family_name.lower() == 'apsk':
            signal_type_matrix[i, SIGNAL_TYPE_FEATURES['is_apsk']] = 1.0
    
    return signal_type_matrix


class EnhancedDatasetGenerator:
    """Generate and save enhanced datasets with positive, null cases, and signal type information"""
    
    def __init__(self, base_spectrogram_dir='final_norm_spectrograms', 
                 output_dir='enhanced_datasets'):
        self.base_spectrogram_dir = base_spectrogram_dir
        self.output_dir = output_dir
        self.family_names = ['analog', 'phase', 'qam', 'apsk']
        
        # Create output directory
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
    
    def generate_null_cases_with_signal_types(self, target_family, null_ratio=0.3):
        """Generate null cases with their signal type characteristics"""
        other_families = [f for f in self.family_names if f != target_family]
        
        num_positive_cases = len(Y_special[target_family])
        num_null_cases = int(num_positive_cases * null_ratio)
        
        print(f"Generating {num_null_cases} null cases with signal types for {target_family}")
        
        # Collect spectrograms with their signal information
        available_data = []  # [(spectrogram_path, family, signal_idx)]
        
        for other_family in other_families:
            spectrogram_dir = f'{self.base_spectrogram_dir}/{other_family}'
            if os.path.exists(spectrogram_dir):
                specs = [f for f in os.listdir(spectrogram_dir) if f.endswith('.npy')]
                
                for spec_file in specs:
                    # Extract signal index from filename (assuming format like "signal_0001.npy")
                    try:
                        signal_idx = int(spec_file.split('_')[1].split('.')[0])
                        if signal_idx < len(Y_special[other_family]):
                            available_data.append((
                                os.path.join(spectrogram_dir, spec_file),
                                other_family,
                                signal_idx
                            ))
                    except (IndexError, ValueError):
                        # Fallback: use sequential numbering
                        signal_idx = len([d for d in available_data if d[1] == other_family])
                        if signal_idx < len(Y_special[other_family]):
                            available_data.append((
                                os.path.join(spectrogram_dir, spec_file),
                                other_family,
                                signal_idx
                            ))
                
                print(f"  Found {len([d for d in available_data if d[1] == other_family])} samples from {other_family}")
        
        if len(available_data) < num_null_cases:
            print(f"Warning: Only {len(available_data)} available, using all")
            num_null_cases = len(available_data)
        
        # Sample null cases
        selected_data = random.sample(available_data, num_null_cases)
        
        # Create null labels (all zeros for target family classification)
        num_classes = Y_special[target_family].shape[1]
        null_labels = np.zeros((num_null_cases, num_classes), dtype=np.float32)
        
        # Generate signal type labels for null cases
        signal_type_labels = []
        signal_info = []  # Store which family and signal index for debugging
        
        for spec_path, family, signal_idx in selected_data:
            # Get signal names for this family
            signal_names = get_signal_names_for_family(family)
            
            if signal_idx < len(signal_names):
                signal_name = signal_names[signal_idx]
                signal_types = create_signal_type_labels(family, [signal_name])
                signal_type_labels.append(signal_types[0])
            else:
                # Fallback: create signal types based on family characteristics
                signal_types = create_signal_type_labels(family, [f'{family}_signal'])
                signal_type_labels.append(signal_types[0])
            
            # Store metadata
            signal_info.append({
                'source_family': family,
                'signal_index': signal_idx,
                'signal_name': signal_names[signal_idx] if signal_idx < len(signal_names) else f'{family}_signal_{signal_idx}'
            })
        
        selected_specs = [data[0] for data in selected_data]
        signal_type_labels = np.array(signal_type_labels)
        
        return selected_specs, null_labels, signal_type_labels, signal_info
    
    def create_enhanced_dataset(self, target_family, null_ratio=0.4):
        """Create complete dataset with positive and null cases and save to disk"""
        print(f"\n{'='*50}")
        print(f"Creating enhanced dataset with signal types for {target_family}")
        print(f"{'='*50}")
        
        # Get positive cases
        positive_dir = f'{self.base_spectrogram_dir}/{target_family}'
        if not os.path.exists(positive_dir):
            raise FileNotFoundError(f"Directory {positive_dir} not found!")
        
        positive_files = [f for f in os.listdir(positive_dir) if f.endswith('.npy')]
        positive_spectrograms = [os.path.join(positive_dir, f) for f in positive_files]
        positive_labels = Y_special[target_family]
        
        # Create signal type labels for positive cases
        signal_names = get_signal_names_for_family(target_family)
        positive_signal_types = create_signal_type_labels(target_family, signal_names)
        
        # Ensure we have enough signal types for all spectrograms
        if len(positive_signal_types) < len(positive_spectrograms):
            # Repeat the signal types to match the number of spectrograms
            repeat_factor = (len(positive_spectrograms) // len(positive_signal_types)) + 1
            positive_signal_types = np.tile(positive_signal_types, (repeat_factor, 1))
            positive_signal_types = positive_signal_types[:len(positive_spectrograms)]
        
        print(f"Positive cases: {len(positive_spectrograms)}")
        print(f"Label shape: {positive_labels.shape}")
        print(f"Signal type shape: {positive_signal_types.shape}")
        
        # Generate null cases with signal types
        null_spectrograms, null_labels, null_signal_types, null_signal_info = \
            self.generate_null_cases_with_signal_types(target_family, null_ratio)
        
        # Create output directory for this family
        family_output_dir = os.path.join(self.output_dir, f"{target_family}_enhanced")
        positive_output_dir = os.path.join(family_output_dir, "positive")
        null_output_dir = os.path.join(family_output_dir, "null")
        
        # Create directories
        Path(positive_output_dir).mkdir(parents=True, exist_ok=True)
        Path(null_output_dir).mkdir(parents=True, exist_ok=True)
        
        # Copy positive spectrograms
        positive_file_list = []
        for i, spec_path in enumerate(positive_spectrograms):
            filename = f"positive_{i:04d}.npy"
            dest_path = os.path.join(positive_output_dir, filename)
            shutil.copy2(spec_path, dest_path)
            positive_file_list.append(dest_path)
        
        # Copy null spectrograms
        null_file_list = []
        for i, spec_path in enumerate(null_spectrograms):
            filename = f"null_{i:04d}.npy"
            dest_path = os.path.join(null_output_dir, filename)
            shutil.copy2(spec_path, dest_path)
            null_file_list.append(dest_path)
        
        # Combine all data
        all_spectrograms = positive_file_list + null_file_list
        all_labels = np.vstack([positive_labels, null_labels])
        all_signal_types = np.vstack([positive_signal_types, null_signal_types])
        
        # Create sample type indicators (1 for positive, 0 for null)
        sample_types = np.concatenate([
            np.ones(len(positive_file_list), dtype=int),
            np.zeros(len(null_file_list), dtype=int)
        ])
        
        # Create signal info for positive cases
        positive_signal_info = []
        for i in range(len(positive_file_list)):
            signal_idx = i % len(signal_names)  # Handle repeated signals
            positive_signal_info.append({
                'source_family': target_family,
                'signal_index': signal_idx,
                'signal_name': signal_names[signal_idx]
            })
        
        all_signal_info = positive_signal_info + null_signal_info
        
        # Shuffle everything together
        indices = np.random.permutation(len(all_spectrograms))
        shuffled_spectrograms = [all_spectrograms[i] for i in indices]
        shuffled_labels = all_labels[indices]
        shuffled_signal_types = all_signal_types[indices]
        shuffled_sample_types = sample_types[indices]
        shuffled_signal_info = [all_signal_info[i] for i in indices]
        
        # Save all data
        np.save(os.path.join(family_output_dir, "labels.npy"), shuffled_labels)
        np.save(os.path.join(family_output_dir, "signal_types.npy"), shuffled_signal_types)
        np.save(os.path.join(family_output_dir, "sample_types.npy"), shuffled_sample_types)
        
        # Save metadata
        metadata = {
            'target_family': target_family,
            'null_ratio': null_ratio,
            'total_samples': len(shuffled_spectrograms),
            'positive_samples': len(positive_file_list),
            'null_samples': len(null_file_list),
            'num_classes': positive_labels.shape[1],
            'signal_type_features': SIGNAL_TYPE_FEATURES,
            'signal_type_dim': len(SIGNAL_TYPE_FEATURES),
            'spectrogram_paths': shuffled_spectrograms,
            'signal_info': shuffled_signal_info,
            'created_with_seed': 42
        }
        
        with open(os.path.join(family_output_dir, "metadata.json"), 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Save file list for easy loading
        with open(os.path.join(family_output_dir, "file_list.txt"), 'w') as f:
            for path in shuffled_spectrograms:
                f.write(f"{path}\n")
        
        print(f"Enhanced dataset saved to: {family_output_dir}")
        print(f"Final dataset: {len(shuffled_spectrograms)} total samples")
        print(f"  - Positive: {len(positive_file_list)} ({len(positive_file_list)/len(shuffled_spectrograms)*100:.1f}%)")
        print(f"  - Null: {len(null_file_list)} ({len(null_file_list)/len(shuffled_spectrograms)*100:.1f}%)")
        print(f"Signal type features: {list(SIGNAL_TYPE_FEATURES.keys())}")
        
        return family_output_dir, metadata
    
    def generate_all_enhanced_datasets(self, null_ratio=0.4):
        """Generate enhanced datasets for all families"""
        results = {}
        
        for family in self.family_names:
            try:
                output_dir, metadata = self.create_enhanced_dataset(family, null_ratio)
                results[family] = {
                    'status': 'success',
                    'output_dir': output_dir,
                    'metadata': metadata
                }
                print(f"✓ Successfully generated enhanced dataset for {family}")
                
            except Exception as e:
                results[family] = {
                    'status': 'failed',
                    'error': str(e)
                }
                print(f"✗ Failed to generate enhanced dataset for {family}: {e}")
        
        # Save summary
        summary_path = os.path.join(self.output_dir, "generation_summary.json")
        with open(summary_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nDataset generation summary saved to: {summary_path}")
        return results


def load_enhanced_dataset(family_dataset_dir):
    """Load an enhanced dataset from disk with signal type information"""
    metadata_path = os.path.join(family_dataset_dir, "metadata.json")
    labels_path = os.path.join(family_dataset_dir, "labels.npy")
    signal_types_path = os.path.join(family_dataset_dir, "signal_types.npy")
    sample_types_path = os.path.join(family_dataset_dir, "sample_types.npy")
    
    # Check if all required files exist
    required_files = [metadata_path, labels_path, signal_types_path, sample_types_path]
    for file_path in required_files:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Required dataset file not found: {file_path}")
    
    # Load metadata
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    # Load arrays
    labels = np.load(labels_path)
    signal_types = np.load(signal_types_path)
    sample_types = np.load(sample_types_path)
    
    # Get spectrogram paths
    spectrogram_paths = metadata['spectrogram_paths']
    
    # Validate that files exist
    existing_indices = []
    for i, path in enumerate(spectrogram_paths):
        if os.path.exists(path):
            existing_indices.append(i)
        else:
            print(f"Warning: File not found: {path}")
    
    if len(existing_indices) != len(spectrogram_paths):
        print(f"Warning: {len(spectrogram_paths) - len(existing_indices)} files missing")
        # Filter to existing files only
        spectrogram_paths = [spectrogram_paths[i] for i in existing_indices]
        labels = labels[existing_indices]
        signal_types = signal_types[existing_indices]
        sample_types = sample_types[existing_indices]
    
    return spectrogram_paths, labels, signal_types, sample_types, metadata


if __name__ == "__main__":
    # Initialize dataset generator
    generator = EnhancedDatasetGenerator()
    
    # Generate enhanced datasets for all families
    print("Starting enhanced dataset generation with signal type information...")
    
    try:
        results = generator.generate_all_enhanced_datasets(null_ratio=0.4)
        print(f"\n{'='*60}")
        print("Dataset Generation Summary:")
        print(f"{'='*60}")
        
        for family, result in results.items():
            if result['status'] == 'success':
                meta = result['metadata']
                print(f"✓ {family.upper():6} - {meta['total_samples']:4d} samples "
                      f"({meta['positive_samples']:3d} pos, {meta['null_samples']:3d} null)")
                print(f"         Signal types: {meta['signal_type_dim']} features")
            else:
                print(f"✗ {family.upper():6} - Failed: {result['error']}")
        
        print(f"\nAll datasets saved in: {generator.output_dir}/")
        print(f"Signal type features: {list(SIGNAL_TYPE_FEATURES.keys())}")
        print(f"{'='*60}")
        
    except Exception as e:
        print(f"Error during dataset generation: {e}")
        import traceback
        traceback.print_exc()