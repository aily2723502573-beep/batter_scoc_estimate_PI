"""
Physics-Informed Transformer (PI-Transformer) for SOC Prediction

This script implements the PI-Transformer model as proposed in the paper:
"Physics-Informed Transformer for State of Charge Estimation of Lithium-Ion Batteries"

"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Import required libraries
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Import utilities
from utils import (
    normalize_dataset, find_dataset_file,
    create_sequences, split_by_cycles, prepare_braatz_sequence_data,
    compute_delta_t, scale_sequence_data, build_sequence_loaders_from_splits,
    EarlyStopping, train_model, evaluate_model, aggregate_per_battery_metrics,
    evaluate_battery_loaders, save_per_battery_metrics, save_per_battery_outputs,
    update_metrics_summary, plot_predictions, plot_training_history, save_metrics
)
import math

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

class BatteryDataset(Dataset):
    """Dataset class that exposes both scaled and raw physics channels."""
    
    def __init__(self, X_scaled, y, delta_t, capacity, X_raw):
        """Initialize dataset with dual-channel inputs for PI-Transformer."""
        if not (len(X_scaled) == len(y) == len(delta_t) == len(capacity) == len(X_raw)):
            raise ValueError("Inconsistent lengths among dataset components.")
        self.X_scaled = torch.FloatTensor(X_scaled)
        self.X_raw = torch.FloatTensor(X_raw)
        self.y = torch.FloatTensor(y)
        self.delta_t = torch.FloatTensor(delta_t)
        self.capacity = torch.FloatTensor(capacity)
    
    def __len__(self):
        return len(self.X_scaled)
    
    def __getitem__(self, idx):
        return (
            self.X_scaled[idx],
            self.y[idx],
            self.delta_t[idx],
            self.capacity[idx],
            self.X_raw[idx],
        )


def prepare_braatz_pi_loaders(args, loader_kwargs):
    """Prepare dataloaders for Braatz splits with physics information."""
    sequence_data = prepare_braatz_sequence_data(
        args.train_dir,
        args.val_dir,
        args.test1_dir,
        args.test2_dir,
        args.window_size,
        include_time=True,
        include_capacity=True
    )

    # Preserve raw sequences before any scaling so the physics branch can access real units
    for entry in sequence_data['train']['batteries']:
        entry['X_raw'] = entry['X'].copy()
    for split_name in ['val', 'test1', 'test2']:
        for entry in sequence_data[split_name]:
            entry['X_raw'] = entry['X'].copy()

    train_X = sequence_data['train']['X']
    train_y = sequence_data['train']['y']
    train_X_raw = train_X.copy()
    train_X_scaled, scaler = scale_sequence_data(train_X, fit=True)
    sequence_data['train']['X'] = train_X_scaled
    sequence_data['train']['time_sequences'] = sequence_data['train'].get('time_sequences')
    train_delta_t = compute_delta_t(sequence_data['train']['time_sequences'])
    train_capacity = sequence_data['train']['capacity']

    train_dataset = BatteryDataset(train_X_scaled, train_y, train_delta_t, train_capacity, train_X_raw)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, **loader_kwargs)
    train_eval_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False, **loader_kwargs)

    for entry in sequence_data['train']['batteries']:
        entry['X'], _ = scale_sequence_data(entry['X'], scaler=scaler, fit=False)
        entry['delta_t'] = compute_delta_t(entry['time_sequences'])

    def combine_entries(entries):
        if not entries:
            raise ValueError("Provided split contains no valid sequences.")
        X_list, y_list, delta_t_list, capacity_list, X_raw_list = [], [], [], [], []
        loaders = []
        for entry in entries:
            raw_values = entry['X_raw']
            entry['X'], _ = scale_sequence_data(entry['X'], scaler=scaler, fit=False)
            delta_t = compute_delta_t(entry['time_sequences'])
            capacity = entry['capacity']
            X_list.append(entry['X'])
            X_raw_list.append(raw_values)
            y_list.append(entry['y'])
            delta_t_list.append(delta_t)
            capacity_list.append(capacity)
            dataset = BatteryDataset(entry['X'], entry['y'], delta_t, capacity, raw_values)
            loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, **loader_kwargs)
            loaders.append((entry['battery_id'], loader))
        X_combined = np.concatenate(X_list, axis=0)
        y_combined = np.concatenate(y_list, axis=0)
        delta_t_combined = np.concatenate(delta_t_list, axis=0)
        capacity_combined = np.concatenate(capacity_list, axis=0)
        X_raw_combined = np.concatenate(X_raw_list, axis=0)
        combined_dataset = BatteryDataset(X_combined, y_combined, delta_t_combined, capacity_combined, X_raw_combined)
        combined_loader = DataLoader(combined_dataset, batch_size=args.batch_size, shuffle=False, **loader_kwargs)
        return combined_dataset, combined_loader, loaders

    val_dataset, val_loader, val_battery_loaders = combine_entries(sequence_data['val'])
    test1_dataset, test1_combined_loader, test1_battery_loaders = combine_entries(sequence_data['test1'])
    test2_dataset, test2_combined_loader, test2_battery_loaders = combine_entries(sequence_data['test2'])

    split_summary = {
        'train_sequences': int(train_dataset.__len__()),
        'val_sequences': int(val_dataset.__len__()),
        'test1_sequences': int(test1_dataset.__len__()),
        'test2_sequences': int(test2_dataset.__len__()),
        'val_batteries': [entry['battery_id'] for entry in sequence_data['val']],
        'test1_batteries': [entry['battery_id'] for entry in sequence_data['test1']],
        'test2_batteries': [entry['battery_id'] for entry in sequence_data['test2']],
    }

    return {
        'train_loader': train_loader,
        'val_loader': val_loader,
        'train_eval_loader': train_eval_loader,
        'val_battery_loaders': val_battery_loaders,
        'test1_battery_loaders': test1_battery_loaders,
        'test2_battery_loaders': test2_battery_loaders,
        'split_summary': split_summary,
    }

class PositionalEncoding(nn.Module):
    """
    Positional encoding for Transformer.
    
    As per Section 3.2.1, Equation 15-16 of the paper.
    """
    
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        # x shape: (seq_len, batch_size, d_model)
        x = x + self.pe[:x.size(0), :]
        return x

class PhysicsInformedEmbedding(nn.Module):
    """
    Physics-Informed Embedding Layer
    
    Explicitly computes SOC evolution using Equation 12 with real-world units and embeds the
    resulting trajectory alongside the raw measurements.
    
    As per Section 3.1 of the paper. This implementation computes the continuous differential
    equation discretization explicitly, rather than learning it.
    """
    
    def __init__(self, d_model=128, dropout=0.2):
        super(PhysicsInformedEmbedding, self).__init__()
        self.d_model = d_model
        
        # Embed physics-computed features into d_model space
        # Input: [ΔSOC_physics, I_raw, T_raw] -> Output: d_model dimensional embedding
        self.physics_embedding = nn.Sequential(
            nn.Linear(3, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, d_model),
            nn.ReLU()
        )
    
    def forward(self, I_raw, T_raw, delta_t, Q_nom):
        """
        Compute physics-based SOC evolution and embed into latent space.
        
        Parameters:
        -----------
        I_raw : torch.Tensor, shape (batch_size, seq_len)
            Current values (I_k) in Amperes (unscaled)
        T_raw : torch.Tensor, shape (batch_size, seq_len)
            Temperature values (T_k) in degrees Celsius (unscaled)
        delta_t : torch.Tensor, shape (batch_size, seq_len)
            Time differences in hours (Δt_k in hours)
        Q_nom : torch.Tensor, shape (batch_size,)
            Nominal capacity in Ah (Q_nom) for each sample
        
        Returns:
        --------
        torch.Tensor, shape (batch_size, seq_len, d_model)
            Physics-informed embedding
        """
        # Equation 12: Compute physics-based SOC change
        # ΔSOC_k = (I_k * Δt_k) / Q_nom
        # Shape: (batch_size, seq_len) / (batch_size, 1) -> (batch_size, seq_len)
        Q_nom_expanded = Q_nom.unsqueeze(1)  # (batch_size, 1)
        
        # Safety check: ensure Q_nom is never zero or too small (would cause division by zero)
        min_capacity = 0.1  # Minimum capacity in Ah to avoid numerical issues
        Q_nom_expanded = torch.clamp(Q_nom_expanded, min=min_capacity)
        
        # Handle any NaN or inf in delta_t
        delta_t = torch.nan_to_num(delta_t, nan=0.0, posinf=1.0, neginf=0.0)
        I_raw = torch.nan_to_num(I_raw, nan=0.0, posinf=0.0, neginf=0.0)
        T_raw = torch.nan_to_num(T_raw, nan=25.0, posinf=25.0, neginf=25.0)
        
        delta_soc_physics = (I_raw * delta_t) / Q_nom_expanded
        
        # Handle any NaN that might result from invalid inputs
        delta_soc_physics = torch.nan_to_num(delta_soc_physics, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # Combine physics-computed ΔSOC with raw signals (no cumulative summation)
        physics_input = torch.stack([delta_soc_physics, I_raw, T_raw], dim=-1)
        
        # Embed: (batch_size, seq_len, 3) -> (batch_size, seq_len, d_model)
        physics_emb = self.physics_embedding(physics_input)
        
        return physics_emb

class AdaptiveNoiseModeling(nn.Module):
    """
    Adaptive Noise and Aging Modeling via Attention
    
    As per Section 3.2.3 of the paper.
    Learns a noise modeling vector n_k from the input sequence using attention.
    """
    
    def __init__(self, d_model=128, nhead=8, dropout=0.2):
        super(AdaptiveNoiseModeling, self).__init__()
        self.d_model = d_model
        
        # Attention-based noise modeling
        # Use a small transformer to learn noise characteristics from sequence
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=False
        )
        self.noise_transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        
        # Project sequence to noise vector
        self.noise_projection = nn.Linear(d_model, d_model)
    
    def forward(self, x):
        """
        Parameters:
        -----------
        x : torch.Tensor, shape (seq_len, batch_size, d_model)
            Encoder output from Transformer
        
        Returns:
        --------
        torch.Tensor, shape (batch_size, d_model)
            Noise modeling vector n_k
        """
        # Apply attention to learn noise characteristics
        noise_features = self.noise_transformer(x)  # (seq_len, batch_size, d_model)
        
        # Average pooling over sequence + projection
        noise_pooled = noise_features.mean(dim=0)  # (batch_size, d_model)
        noise_vector = self.noise_projection(noise_pooled)  # (batch_size, d_model)
        
        return noise_vector

class PITransformerModel(nn.Module):
    """
    Physics-Informed Transformer (PI-Transformer) for SOC Prediction
    
    Implements the architecture from the paper:
    - Section 3.1: Physics-Informed Embedding
    - Section 3.2.1: Transformer Input and Embedding Layer
    - Section 3.2.2: Transformer Encoder Layer
    - Section 3.2.3: Adaptive Noise and Aging Modeling
    """
    
    def __init__(self, input_size=3, d_model=128, nhead=8, num_layers=2, 
                 dim_feedforward=512, dropout=0.2):
        super(PITransformerModel, self).__init__()
        
        self.input_size = input_size  # V, I, T
        self.d_model = d_model
        
        # Physics-Informed Embedding (Section 3.1)
        # Maps I and T to physics-aware representation
        self.physics_embedding = PhysicsInformedEmbedding(d_model, dropout)
        
        # Data-Driven Transformer Branch (Section 3.2.1)
        # Standard embedding for all features V, I, T
        self.data_embedding = nn.Linear(input_size, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model)
        
        # Transformer Encoder (Section 3.2.2)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=False
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Adaptive Noise Modeling (Section 3.2.3)
        self.noise_modeling = AdaptiveNoiseModeling(d_model, nhead, dropout)
        
        # Dual-Branch Fusion: Learnable combination of physics and data embeddings
        self.fusion_gate = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
        )
        
        # Dual-Branch Fusion and Output (Section 3.2.3, Equation 25-26)
        # Concatenate h_k* (data-driven) with n_k (noise modeling)
        # Then pass through FC with Sigmoid (as per Equation 26)
        self.fusion_fc = nn.Linear(2 * d_model, 1)  # g = Concat(h_k*, n_k) -> SOC
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x_scaled, x_raw, delta_t=None, Q_nom=None):
        """
        Forward pass of PI-Transformer.
        
        Parameters:
        -----------
        x_scaled : torch.Tensor, shape (batch_size, seq_len, input_size)
            Standardized features [V, I, T] for the data-driven branch
        x_raw : torch.Tensor, shape (batch_size, seq_len, input_size)
            Raw features [V, I, T] for the physics branch
        delta_t : torch.Tensor, optional, shape (batch_size, seq_len)
            Time differences in hours (Δt_k) for physics computation
        Q_nom : torch.Tensor, optional, shape (batch_size,)
            Nominal capacity in Ah (Q_nom) for each sample
        
        Returns:
        --------
        torch.Tensor, shape (batch_size,)
            Predicted SOC values (in [0, 1] due to Sigmoid)
        """
        batch_size, seq_len, _ = x_scaled.shape
        
        # Raw features for physics branch
        I_raw = x_raw[:, :, 1]
        T_raw = x_raw[:, :, 2]
        
        # Branch 1: Physics-Informed Embedding (I, T, Δt, Q_nom) -> physics representation
        # Always use physics for PI-Transformer (delta_t and Q_nom must be provided)
        if delta_t is not None and Q_nom is not None:
            physics_emb = self.physics_embedding(I_raw, T_raw, delta_t, Q_nom)
        else:
            raise ValueError("PI-Transformer requires delta_t and Q_nom for physics-informed embedding")
        
        # Branch 2: Data-Driven Embedding (V, I, T) -> standard transformer
        # Equation 14: X = Embed(X_k) = X_k * W_e + b_e ∈ R^{l×d_model}
        data_emb = self.data_embedding(x_scaled)  # (batch_size, seq_len, d_model)
        
        # Dual-Branch Fusion: Learnable gating per time-step
        fusion_input = torch.cat([data_emb, physics_emb], dim=-1)
        alpha = torch.sigmoid(self.fusion_gate(fusion_input))
        fused_emb = alpha * data_emb + (1 - alpha) * physics_emb  # (batch_size, seq_len, d_model)
        
        # Transpose for transformer: (batch_size, seq_len, d_model) -> (seq_len, batch_size, d_model)
        # At this point, fused_emb is X (the embedded representation) ∈ R^{l×d_model}
        fused_emb = fused_emb.transpose(0, 1)  # X shape: (seq_len, batch_size, d_model)
        
        # Add positional encoding: Z^{(0)} = X + PE
        z_0 = self.pos_encoder(fused_emb)  # (seq_len, batch_size, d_model)
        
        # Section 3.2.2: Transformer Encoder
        # Equations 17-23: Multi-head attention + Feed-forward with residual connections
        # z_L = Z^{(L)} ∈ R^{l×d_model} after L encoder layers
        z_L = self.transformer_encoder(z_0)  # (seq_len, batch_size, d_model)
        
        # Equation 24: h_k* ∈ R^{d_model} (extract last time-step representation)
        h_star = z_L[-1, :, :]  # (batch_size, d_model)
        
        # Section 3.2.3: Adaptive Noise and Aging Modeling
        # n_k is derived from the input sequence using attention
        n_k = self.noise_modeling(z_L)  # (batch_size, d_model)
        
        # Equation 25: g = Concat(h_k*, n_k) ∈ R^{2d_model}
        g = torch.cat([h_star, n_k], dim=-1)  # (batch_size, 2*d_model)
        
        # Equation 26: SOC_{k+1} = σ(W_g * g + b_g)
        # where W_g ∈ R^{1×2d_model}, b_g ∈ R, σ is Sigmoid activation
        soc_pred = self.sigmoid(self.fusion_fc(g))  # (batch_size, 1)
        
        result = soc_pred.squeeze()  # (batch_size,)
        
        # Final NaN check: if any NaN values exist, replace with a safe value (0.5)
        # This prevents the entire evaluation from failing
        if torch.any(torch.isnan(result)):
            result = torch.nan_to_num(result, nan=0.5, posinf=1.0, neginf=0.0)
            # Clamp to valid SOC range [0, 1]
            result = torch.clamp(result, 0.0, 1.0)
        
        return result


def prepare_data_for_pitransformer(df, window_size=50, test_size=0.2, val_size=0.2, split_method='cycle'):
    """Prepare data for PI-Transformer model training."""
    # Select features as per paper: voltage (V), current (I), temperature (T)
    feature_cols = ['voltage_measured', 'current', 'temperature']
    target_col = 'soc'
    
    # We also need 'time' and 'capacity' for physics-informed embedding
    # 'time' is needed to compute Δt, 'capacity' is Q_nom
    
    # Helper function to create time sequences
    def create_time_sequences(time_array, window_size):
        """Create time sequences for physics embedding."""
        return np.array([time_array[i:i+window_size] 
                         for i in range(len(time_array) - window_size)])
    
    if split_method == 'cycle':
        print(f"\nSplitting by cycles (split_method='cycle')...")
        train_df, val_df, test_df, train_cycles, val_cycles, test_cycles = split_by_cycles(
            df, test_size=test_size, val_size=val_size
        )
        
        print(f"Train cycles: {len(train_cycles)} cycles (cycle {train_cycles[0]}-{train_cycles[-1]})")
        print(f"Validation cycles: {len(val_cycles)} cycles (cycle {val_cycles[0]}-{val_cycles[-1]})")
        print(f"Test cycles: {len(test_cycles)} cycles (cycle {test_cycles[0]}-{test_cycles[-1]})")
        
        print(f"\nCreating sequences with window size {window_size}...")
        
        # Prepare data with features + target + time + capacity
        train_data = train_df[feature_cols + [target_col]].values
        train_time = train_df['time'].values
        train_capacity = train_df['capacity'].values
        target_col_idx = len(feature_cols)
        X_train, y_train = create_sequences(train_data, window_size, target_col_idx)
        X_train_time = create_time_sequences(train_time, window_size)
        X_train_capacity = train_capacity[window_size:].copy()  # Capacity for each sequence
        
        val_data = val_df[feature_cols + [target_col]].values
        val_time = val_df['time'].values
        val_capacity = val_df['capacity'].values
        X_val, y_val = create_sequences(val_data, window_size, target_col_idx)
        X_val_time = create_time_sequences(val_time, window_size)
        X_val_capacity = val_capacity[window_size:].copy()
        
        test_data = test_df[feature_cols + [target_col]].values
        test_time = test_df['time'].values
        test_capacity = test_df['capacity'].values
        X_test, y_test = create_sequences(test_data, window_size, target_col_idx)
        X_test_time = create_time_sequences(test_time, window_size)
        X_test_capacity = test_capacity[window_size:].copy()
        
    else:  # sequential split
        print(f"\nSplitting sequentially (split_method='sequential')...")
        all_data = df[feature_cols + [target_col]].values
        target_col_idx = len(feature_cols)
        
        print(f"Creating sequences with window size {window_size}...")
        X, y = create_sequences(all_data, window_size, target_col_idx)
        
        # Also create sequences for time and capacity
        all_time = df['time'].values
        all_capacity = df['capacity'].values
        X_time = create_time_sequences(all_time, window_size)
        X_capacity = all_capacity[window_size:].copy()
        
        print(f"Total sequences created: {len(X)}")
        
        # Split into train, validation, and test sets
        # Calculate split indices (sequential split, no shuffle)
        n_samples = len(X)
        test_start = int(n_samples * (1 - test_size))
        val_start = int(test_start * (1 - val_size))
        
        # Split indices
        train_idx = slice(0, val_start)
        val_idx = slice(val_start, test_start)
        test_idx = slice(test_start, n_samples)
        
        # Split data
        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]
        X_test, y_test = X[test_idx], y[test_idx]
        
        # Split time sequences
        X_train_time = X_time[train_idx]
        X_val_time = X_time[val_idx]
        X_test_time = X_time[test_idx]
        
        # Split capacity
        X_train_capacity = X_capacity[train_idx]
        X_val_capacity = X_capacity[val_idx]
        X_test_capacity = X_capacity[test_idx]
    
    print(f"\nFinal split sizes:")
    print(f"  Train samples: {len(X_train)}")
    print(f"  Validation samples: {len(X_val)}")
    print(f"  Test samples: {len(X_test)}")
    
    # Keep raw copies (required for physics branch)
    X_train_raw = X_train.copy()
    X_val_raw = X_val.copy()
    X_test_raw = X_test.copy()
    
    # Helper functions for data processing
    def scale_features(X, scaler, fit=False):
        """Scale features using StandardScaler."""
        n_samples, n_timesteps, n_features = X.shape
        X_reshaped = X.reshape(-1, n_features)
        if fit:
            X_scaled = scaler.fit_transform(X_reshaped)
        else:
            X_scaled = scaler.transform(X_reshaped)
        return X_scaled.reshape(n_samples, n_timesteps, n_features)
    
    # Normalize features
    scaler_X = StandardScaler()
    X_train_scaled = scale_features(X_train_raw, scaler_X, fit=True)
    X_val_scaled = scale_features(X_val_raw, scaler_X, fit=False)
    X_test_scaled = scale_features(X_test_raw, scaler_X, fit=False)
    
    # Compute time differences (Δt) in hours for physics embedding
    # For each sequence, compute Δt_k = time[k] - time[k-1] (convert seconds to hours)
    def compute_delta_t(time_sequences):
        """Compute time differences Δt in hours for each sequence."""
        delta_t_list = []
        for seq in time_sequences:
            # seq shape: (window_size,) - 1D array of time values in seconds
            seq = np.asarray(seq).flatten()
            
            # Compute differences: Δt[k] = time[k] - time[k-1], with Δt[0] = 0
            delta_t_seconds = np.zeros_like(seq, dtype=np.float64)
            delta_t_seconds[1:] = np.diff(seq)  # First element stays 0
            
            delta_t_hours = delta_t_seconds / 3600.0  # Convert to hours
            delta_t_list.append(delta_t_hours)
        return np.array(delta_t_list)  # (n_samples, window_size)
    
    X_train_delta_t = compute_delta_t(X_train_time)
    X_val_delta_t = compute_delta_t(X_val_time)
    X_test_delta_t = compute_delta_t(X_test_time)
    
    return (X_train_scaled, X_val_scaled, X_test_scaled,
            X_train_raw, X_val_raw, X_test_raw,
            y_train, y_val, y_test, scaler_X,
            X_train_delta_t, X_val_delta_t, X_test_delta_t,
            X_train_capacity, X_val_capacity, X_test_capacity)

# Forward function wrapper for PI-Transformer with physics inputs
def pitransformer_forward(model, batch_X_scaled, batch_delta_t, batch_Q_nom, batch_X_raw):
    """Forward function for PI-Transformer that handles physics inputs."""
    # delta_t should always have shape (batch_size, seq_len) from compute_delta_t()
    # This check is kept as a safety measure, but should rarely trigger
    assert batch_delta_t.dim() == 2, f"Expected delta_t dim 2, got {batch_delta_t.dim()}"
    return model(batch_X_scaled, batch_X_raw, batch_delta_t, batch_Q_nom)

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Train Physics-Informed Transformer (PI-Transformer) for SOC Prediction',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument('--dataset', type=str, default='B0005',
                       help='Battery dataset to use (e.g., B0005, B0006)')
    
    parser.add_argument('--window_size', type=int, default=50,
                       help='Historical window length (sequence length)')
    parser.add_argument('--batch_size', type=int, default=1536,
                       help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Learning rate for optimizer')
    parser.add_argument('--d_model', type=int, default=128,
                       help='Model dimension (hidden size)')
    parser.add_argument('--nhead', type=int, default=8,
                       help='Number of attention heads')
    parser.add_argument('--num_layers', type=int, default=2,
                       help='Number of Transformer encoder layers')
    parser.add_argument('--dim_feedforward', type=int, default=512,
                       help='Feedforward network dimension')
    parser.add_argument('--dropout', type=float, default=0.2,
                       help='Dropout rate')
    parser.add_argument('--num_epochs', type=int, default=10,
                       help='Maximum number of training epochs')
    parser.add_argument('--patience', type=int, default=3,
                       help='Early stopping patience')
    parser.add_argument('--test_size', type=float, default=0.2,
                       help='Proportion of data for testing')
    parser.add_argument('--val_size', type=float, default=0.2,
                       help='Proportion of training data for validation')
    parser.add_argument('--split_method', type=str, default='cycle',
                       choices=['cycle', 'sequential'],
                       help='Data splitting method: cycle or sequential')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                       help='L2 regularization coefficient (λ in Equation 5)')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use for training (e.g., cuda, cpu)')
    parser.add_argument('--train_dir', type=str, default=None,
                        help='Path to pre-split training directory (processed/train)')
    parser.add_argument('--val_dir', type=str, default=None,
                        help='Path to pre-split validation directory (processed/val集)')
    parser.add_argument('--test1_dir', type=str, default=None,
                        help='Path to pre-split Test Set 1 directory (processed/test1)')
    parser.add_argument('--test2_dir', type=str, default=None,
                        help='Path to pre-split Test Set 2 directory (processed/test2)')
    
    return parser.parse_args()

def main():
    """Main training function."""
    args = parse_args()
    
    print("=" * 60)
    print(f"Physics-Informed Transformer (PI-Transformer) - {args.dataset} Dataset")
    print("=" * 60)
    
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available on this system.")
    print(f"\nUsing device: {device}")

    loader_kwargs = {
        'num_workers': 8,
        'pin_memory': True,
        'persistent_workers': True,
        'prefetch_factor': 4,
    }

    use_split_dirs = any([args.train_dir, args.val_dir, args.test1_dir, args.test2_dir])

    if use_split_dirs:
        required_paths = {
            'train_dir': args.train_dir,
            'val_dir': args.val_dir,
            'test1_dir': args.test1_dir,
            'test2_dir': args.test2_dir,
        }
        missing = [name for name, path in required_paths.items() if path is None]
        if missing:
            raise ValueError(f"Missing required split directories: {missing}")

        print("\nUsing pre-split Braatz dataset directories:")
        for name, path in required_paths.items():
            print(f"  {name}: {path}")

        loaders = prepare_braatz_pi_loaders(args, loader_kwargs)
        train_loader = loaders['train_loader']
        val_loader = loaders['val_loader']
        train_eval_loader = loaders['train_eval_loader']
        val_battery_loaders = loaders['val_battery_loaders']
        test1_battery_loaders = loaders['test1_battery_loaders']
        test2_battery_loaders = loaders['test2_battery_loaders']
        split_summary = loaders['split_summary']
        test_loader = None

        print("\nSplit summary:")
        print(f"  Train sequences: {split_summary['train_sequences']}")
        print(f"  Val sequences: {split_summary['val_sequences']} ({len(split_summary['val_batteries'])} batteries)")
        print(f"  Test1 sequences: {split_summary['test1_sequences']} ({len(split_summary['test1_batteries'])} batteries)")
        print(f"  Test2 sequences: {split_summary['test2_sequences']} ({len(split_summary['test2_batteries'])} batteries)")

    else:
        # Load data (supports both NASA and Braatz formats)
        data_file = find_dataset_file(args.dataset)
        if data_file is None:
            print(f"\nERROR: Dataset file not found for: {args.dataset}")
            if os.path.isdir('data/processed'):
                nasa_files = [f.replace('_soc_data.csv', '') for f in os.listdir('data/processed') if f.endswith('_soc_data.csv')]
                braatz_files = [f.replace('_detailed.csv', '') for f in os.listdir('data/processed') if f.endswith('_detailed.csv')]
                print(f"Available NASA datasets: {sorted(nasa_files)[:10]}...")
                print(f"Available Braatz datasets: {sorted(braatz_files)[:10]}...")
            else:
                print("Directory 'data/processed' not found.")
            return

        print(f"\n1. Loading {args.dataset} dataset...")
        df = pd.read_csv(data_file)
        df = normalize_dataset(df)
        df['soc'] = pd.to_numeric(df['soc'], errors='coerce')
        initial_len = len(df)
        df = df.dropna(subset=['soc'])
        if len(df) < initial_len:
            print(f"   Warning: Removed {initial_len - len(df)} rows with invalid SOC values")
        print(f"   Loaded {len(df)} samples")
        print(f"   Cycles: {df['cycle_number'].nunique()}")
        print(f"   SOC range: {df['soc'].min():.4f} to {df['soc'].max():.4f}")

        print("\n2. Preparing data...")
        print(f"   Window size: {args.window_size}")
        print(f"   Split method: {args.split_method}")
        print(f"   Train/Val/Test split: {(1-args.test_size-args.val_size)*100:.0f}%/{args.val_size*100:.0f}%/{args.test_size*100:.0f}%")
        data_result = prepare_data_for_pitransformer(
            df, window_size=args.window_size, test_size=args.test_size, val_size=args.val_size,
            split_method=args.split_method
        )
        (
            X_train_scaled, X_val_scaled, X_test_scaled,
            X_train_raw, X_val_raw, X_test_raw,
            y_train, y_val, y_test, scaler_X,
            X_train_delta_t, X_val_delta_t, X_test_delta_t,
            X_train_capacity, X_val_capacity, X_test_capacity,
        ) = data_result

        train_dataset = BatteryDataset(
            X_train_scaled, y_train, X_train_delta_t, X_train_capacity, X_train_raw
        )
        val_dataset = BatteryDataset(
            X_val_scaled, y_val, X_val_delta_t, X_val_capacity, X_val_raw
        )
        test_dataset = BatteryDataset(
            X_test_scaled, y_test, X_test_delta_t, X_test_capacity, X_test_raw
        )

        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, **loader_kwargs)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, **loader_kwargs)
        train_eval_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False, **loader_kwargs)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, **loader_kwargs)
        val_battery_loaders = []
        test1_battery_loaders = []
        test2_battery_loaders = []
        split_summary = None
    
    print("\n3. Building PI-Transformer model...")
    print(f"   Physics-Informed Embedding: Enabled (always)")
    print(f"   d_model: {args.d_model}")
    print(f"   Number of heads: {args.nhead}")
    print(f"   Number of layers: {args.num_layers}")
    print(f"   Feedforward dim: {args.dim_feedforward}")
    print(f"   Dropout: {args.dropout}")
    first_batch = next(iter(train_loader))
    if isinstance(first_batch, (list, tuple)):
        sample_features = first_batch[0]
    else:
        sample_features = first_batch
    input_size = sample_features.shape[2]
    
    model = PITransformerModel(
        input_size=input_size,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout
    )
    model = model.to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    
    print("\n4. Training model...")
    print(f"   Batch size: {args.batch_size}")
    print(f"   Learning rate: {args.learning_rate}")
    print(f"   Weight decay (L2 regularization): {args.weight_decay}")
    print(f"   Max epochs: {args.num_epochs}")
    print(f"   Early stopping: patience={args.patience}, min_delta=0.0")
    train_losses, val_losses, early_stopping = train_model(
        model, train_loader, val_loader,
        num_epochs=args.num_epochs, learning_rate=args.learning_rate, device=device,
        early_stopping_patience=args.patience, early_stopping_min_delta=0.0,
        forward_fn=pitransformer_forward, weight_decay=args.weight_decay,
        train_eval_loader=train_eval_loader,
        log_train_metrics=True,
        log_val_metrics=True
    )
    
    results_dir = f'results/pi_transformer/{args.dataset}'
    os.makedirs(results_dir, exist_ok=True)
    metrics_for_logging = None

    if use_split_dirs:
        print("\n5. Evaluating on Braatz splits...")
        train_metrics, train_y_true, train_y_pred = evaluate_model(
            model, train_eval_loader, device=device, forward_fn=pitransformer_forward
        )
        metrics_for_logging = train_metrics
        val_results = evaluate_battery_loaders(
            model, val_battery_loaders, device=device, forward_fn=pitransformer_forward
        )
        test1_results = evaluate_battery_loaders(
            model, test1_battery_loaders, device=device, forward_fn=pitransformer_forward
        )
        test2_results = evaluate_battery_loaders(
            model, test2_battery_loaders, device=device, forward_fn=pitransformer_forward
        )

        def _aggregate(results):
            return aggregate_per_battery_metrics([res['metrics'] for res in results]) if results else {'mean': {}, 'std': {}}

        val_agg = _aggregate(val_results)
        test1_agg = _aggregate(test1_results)
        test2_agg = _aggregate(test2_results)

        print("\n" + "=" * 60)
        print("Train Set Performance (pooled):")
        print("=" * 60)
        for metric_name, metric_value in train_metrics.items():
            print(f"  {metric_name}: {metric_value:.6f}")

        metric_alias = {'MSE': 'MSE', 'RMSE': 'RMSE', 'MAE': 'MAE', 'R\u00B2': 'R2'}

        def _print_split(label, agg):
            if not agg['mean']:
                print(f"\n{label}: No data available.")
                return
            print(f"\n{label} (per-battery mean ± std):")
            for key, alias in metric_alias.items():
                if key in agg['mean']:
                    mean_val = agg['mean'][key]
                    std_val = agg['std'][key]
                    print(f"  {alias}: {mean_val:.6f} ± {std_val:.6f}")

        _print_split("Validation Set", val_agg)
        _print_split("Test Set 1", test1_agg)
        _print_split("Test Set 2", test2_agg)
        print("\n" + "=" * 60)

        train_dir_path = os.path.join(results_dir, 'train')
        os.makedirs(train_dir_path, exist_ok=True)
        train_predictions_df = pd.DataFrame({
            'sample_index': np.arange(len(train_y_true)),
            'true_soc': train_y_true,
            'predicted_soc': train_y_pred
        })
        train_predictions_path = os.path.join(train_dir_path, 'predictions.csv')
        train_predictions_df.to_csv(train_predictions_path, index=False)
        train_fig = plot_predictions(train_y_true, train_y_pred, f"PI-Transformer - Train - {args.dataset}")
        train_plot_path = os.path.join(train_dir_path, 'results.png')
        plt.savefig(train_plot_path, dpi=300, bbox_inches='tight')
        plt.close(train_fig)

        val_metrics_path = save_per_battery_metrics(results_dir, 'val', val_results)
        test1_metrics_path = save_per_battery_metrics(results_dir, 'test1', test1_results)
        test2_metrics_path = save_per_battery_metrics(results_dir, 'test2', test2_results)

        save_per_battery_outputs(results_dir, 'val', val_results, 'PI-Transformer')
        save_per_battery_outputs(results_dir, 'test1', test1_results, 'PI-Transformer')
        save_per_battery_outputs(results_dir, 'test2', test2_results, 'PI-Transformer')

        metrics_row = {
            'Model': 'pi_transformer',
            'Dataset': args.dataset,
            'WindowSize': args.window_size,
            'd_model': args.d_model,
            'nhead': args.nhead,
            'num_layers': args.num_layers,
            'dim_feedforward': args.dim_feedforward,
            'Dropout': args.dropout,
            'LearningRate': args.learning_rate,
            'BatchSize': args.batch_size,
            'WeightDecay': args.weight_decay,
            'Train_MSE': train_metrics['MSE'],
            'Train_RMSE': train_metrics['RMSE'],
            'Train_MAE': train_metrics['MAE'],
            'Train_R2': train_metrics['R\u00B2'],
            'Val_Batteries': len(val_results),
            'Test1_Batteries': len(test1_results),
            'Test2_Batteries': len(test2_results),
        }

        for metric_key, alias in metric_alias.items():
            metrics_row[f'Val_{alias}_Mean'] = val_agg['mean'].get(metric_key, np.nan)
            metrics_row[f'Val_{alias}_Std'] = val_agg['std'].get(metric_key, np.nan)
            metrics_row[f'Test1_{alias}_Mean'] = test1_agg['mean'].get(metric_key, np.nan)
            metrics_row[f'Test1_{alias}_Std'] = test1_agg['std'].get(metric_key, np.nan)
            metrics_row[f'Test2_{alias}_Mean'] = test2_agg['mean'].get(metric_key, np.nan)
            metrics_row[f'Test2_{alias}_Std'] = test2_agg['std'].get(metric_key, np.nan)

        summary_path = update_metrics_summary(results_dir, metrics_row)
        print(f"\nMetrics summary saved to: {summary_path}")
        if val_metrics_path:
            print(f"Validation per-battery metrics: {val_metrics_path}")
        if test1_metrics_path:
            print(f"Test1 per-battery metrics: {test1_metrics_path}")
        if test2_metrics_path:
            print(f"Test2 per-battery metrics: {test2_metrics_path}")

    else:
        print("\n5. Evaluating on test set...")
        metrics, y_true, y_pred = evaluate_model(
            model, test_loader, device=device, forward_fn=pitransformer_forward
        )

        print("\n" + "=" * 60)
        print("Test Set Performance:")
        print("=" * 60)
        for metric_name, metric_value in metrics.items():
            print(f"  {metric_name}: {metric_value:.6f}")
        print("=" * 60)

        predictions_df = pd.DataFrame({
            'sample_index': range(len(y_true)),
            'true_soc': y_true,
            'predicted_soc': y_pred
        })
        predictions_file = os.path.join(results_dir, 'test_predictions.csv')
        predictions_df.to_csv(predictions_file, index=False)
        print(f"\nSaved test predictions to: {predictions_file}")

        fig = plot_predictions(y_true, y_pred, f"PI-Transformer Model - {args.dataset}")
        results_plot = os.path.join(results_dir, 'results.png')
        plt.savefig(results_plot, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved plot to: {results_plot}")

        metrics_for_logging = metrics

    print("\n6. Plotting training history...")
    history_plot = plot_training_history(
        train_losses, val_losses, train_loader, val_loader,
        model, device, 'pi_transformer', args.dataset,
        forward_fn=pitransformer_forward
    )
    print(f"   Saved training history to: {history_plot}")
    
    print("\n7. Saving model...")
    os.makedirs('models', exist_ok=True)
    model_filename = f'models/pi_transformer_{args.dataset}_model.pth'
    torch.save(model.state_dict(), model_filename)
    print(f"   Saved model to: {model_filename}")
    
    if metrics_for_logging is not None:
        print("\n8. Saving evaluation metrics...")
        hyperparams_dict = {
            'window_size': args.window_size,
            'batch_size': args.batch_size,
            'learning_rate': args.learning_rate,
            'd_model': args.d_model,
            'nhead': args.nhead,
            'num_layers': args.num_layers,
            'dim_feedforward': args.dim_feedforward,
            'dropout': args.dropout,
            'use_physics': True  # Always enabled for PI-Transformer
        }
        metrics_file, metrics_txt_file = save_metrics(
            metrics_for_logging, args, early_stopping, train_losses, 'pi_transformer',
            hyperparams_dict=hyperparams_dict
        )
        print(f"   Saved metrics to: {metrics_file}")
        print(f"   Saved metrics (text) to: {metrics_txt_file}")
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)

if __name__ == '__main__':
    main()
