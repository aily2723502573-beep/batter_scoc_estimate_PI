"""
Training utility functions for SOC prediction.

Common training functions used across all model training scripts.
"""

import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from .visualization_utils import plot_predictions


class EarlyStopping:
    """Early stopping callback to stop training when validation loss stops improving."""
    
    def __init__(self, patience=10, min_delta=0.0, restore_best_weights=True, verbose=True):
        """
        Parameters:
        -----------
        patience : int
            Number of epochs to wait after last improvement before stopping
        min_delta : float
            Minimum change to qualify as an improvement
        restore_best_weights : bool
            Whether to restore model weights from the best epoch
        verbose : bool
            Whether to print early stopping messages
        """
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.verbose = verbose
        self.best_loss = float('inf')
        self.counter = 0
        self.best_epoch = 0
        self.early_stop = False
        self.best_model_state = None
    
    def __call__(self, val_loss, model, epoch):
        """
        Check if early stopping should be triggered.
        
        Returns:
        --------
        bool : True if training should stop, False otherwise
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.counter = 0
            if self.restore_best_weights:
                self.best_model_state = model.state_dict().copy()
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print(f'\nEarly stopping triggered! Best validation loss: {self.best_loss:.6f} at epoch {self.best_epoch + 1}')
                return True
            return False
    
    def restore(self, model):
        """Restore model to best weights."""
        if self.restore_best_weights and self.best_model_state is not None:
            model.load_state_dict(self.best_model_state)
            if self.verbose:
                print(f'Model weights restored to epoch {self.best_epoch + 1} (best validation loss: {self.best_loss:.6f})')


def train_model(model, train_loader, val_loader, num_epochs=50, learning_rate=0.001,
                device='cpu', early_stopping_patience=10, early_stopping_min_delta=0.0,
                forward_fn=None, weight_decay=0.0, train_eval_loader=None,
                log_train_metrics=False, log_val_metrics=False):
    """
    Generic training function for all models.
    
    Parameters:
    -----------
    model : torch.nn.Module
        Model to train
    train_loader : DataLoader
        Training data loader
    val_loader : DataLoader
        Validation data loader
    num_epochs : int
        Maximum number of epochs
    learning_rate : float
        Learning rate for optimizer
    device : str
        Device to train on ('cpu' or 'cuda')
    early_stopping_patience : int
        Early stopping patience
    early_stopping_min_delta : float
        Minimum delta for early stopping
    forward_fn : callable, optional
        Custom forward function for models with special inputs (e.g., PI-Transformer).
        If None, uses standard model(batch_X).
    weight_decay : float, optional
        L2 regularization coefficient (λ in the paper). Default: 0.0 (no regularization).
    train_eval_loader : DataLoader, optional
        Deterministic training loader (no shuffling) used for logging metrics.
    log_train_metrics : bool
        Whether to log training metrics at the end of each epoch.
    log_val_metrics : bool
        Whether to log validation metrics at the end of each epoch.
        
    Returns:
    --------
    train_losses : list
        Training losses per epoch
    val_losses : list
        Validation losses per epoch
    early_stopping : EarlyStopping
        Early stopping object with best model state
    """
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    # Initialize early stopping
    early_stopping = EarlyStopping(
        patience=early_stopping_patience,
        min_delta=early_stopping_min_delta,
        restore_best_weights=True,
        verbose=True
    )
    
    train_losses = []
    val_losses = []
    epoch_history = []

    def _compute_metrics_from_batches(target_batches, pred_batches):
        """Compute regression metrics from batched numpy arrays."""
        if not target_batches or not pred_batches:
            return {}
        y_true = np.concatenate([np.asarray(batch).reshape(-1) for batch in target_batches], axis=0)
        y_pred = np.concatenate([np.asarray(batch).reshape(-1) for batch in pred_batches], axis=0)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        return {
            'MSE': float(mse),
            'RMSE': float(rmse),
            'MAE': float(mae),
            'R\u00B2': float(r2),
        }

    epoch_pbar = tqdm(range(num_epochs), desc='Training Progress', unit='epoch')

    for epoch in epoch_pbar:
        # Training
        model.train()
        train_loss = 0.0
        train_target_batches = [] if log_train_metrics else None
        train_pred_batches = [] if log_train_metrics else None
        
        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]',
                         leave=False, unit='batch')
        
        for batch_data in train_pbar:
            if forward_fn is not None:
                # Custom forward function (e.g., for PI-Transformer with delta_t, Q_nom)
                batch_X, batch_y, *extra_data = batch_data
                batch_X = batch_X.to(device)
                batch_y = batch_y.to(device)
                extra_data = [d.to(device) for d in extra_data]
                
                optimizer.zero_grad()
                outputs = forward_fn(model, batch_X, *extra_data)
            else:
                # Standard forward pass
                batch_X, batch_y = batch_data
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                
                optimizer.zero_grad()
                outputs = model(batch_X)
            
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_pbar.set_postfix({'loss': f'{loss.item():.6f}'})

            if log_train_metrics:
                train_target_batches.append(batch_y.detach().cpu().numpy())
                train_pred_batches.append(outputs.detach().cpu().numpy())

        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_target_batches = [] if log_val_metrics else None
        val_pred_batches = [] if log_val_metrics else None
        
        val_pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Val]',
                      leave=False, unit='batch')
        
        with torch.no_grad():
            for batch_data in val_pbar:
                if forward_fn is not None:
                    batch_X, batch_y, *extra_data = batch_data
                    batch_X = batch_X.to(device)
                    batch_y = batch_y.to(device)
                    extra_data = [d.to(device) for d in extra_data]
                    
                    outputs = forward_fn(model, batch_X, *extra_data)
                else:
                    batch_X, batch_y = batch_data
                    batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                    outputs = model(batch_X)
                
                loss = criterion(outputs, batch_y)
                val_loss += loss.item()
                val_pbar.set_postfix({'loss': f'{loss.item():.6f}'})

                if log_val_metrics:
                    val_target_batches.append(batch_y.detach().cpu().numpy())
                    val_pred_batches.append(outputs.detach().cpu().numpy())
        
        val_loss /= len(val_loader)
        val_losses.append(val_loss)

        epoch_metrics = {}
        if log_train_metrics and train_eval_loader is not None:
            train_epoch_metrics, _, _ = evaluate_model(
                model, train_eval_loader, device=device, forward_fn=forward_fn,
                show_progress=False
            )
            epoch_metrics['train'] = train_epoch_metrics
        elif log_train_metrics and train_target_batches is not None:
            epoch_metrics['train'] = _compute_metrics_from_batches(
                train_target_batches, train_pred_batches
            )
        if log_val_metrics and val_target_batches is not None:
            epoch_metrics['val'] = _compute_metrics_from_batches(
                val_target_batches, val_pred_batches
            )

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        # Check early stopping
        previous_best = early_stopping.best_loss
        should_stop = early_stopping(val_loss, model, epoch)
        improved = (val_loss < previous_best - early_stopping.min_delta)
        
        # Update epoch progress bar
        if improved:
            status = '✓ Improved'
        else:
            status = f'No improvement ({early_stopping.counter}/{early_stopping.patience})'
        epoch_pbar.set_postfix({
            'train_loss': f'{train_loss:.6f}',
            'val_loss': f'{val_loss:.6f}',
            'lr': f'{current_lr:.6f}',
            'best': f'{early_stopping.best_loss:.6f}',
            'status': status
        })

        if epoch_metrics:
            log_parts = [f"Epoch {epoch + 1}/{num_epochs}"]
            if 'train' in epoch_metrics and epoch_metrics['train']:
                tm = epoch_metrics['train']
                log_parts.append(
                    "Train MSE: {MSE:.6f} RMSE: {RMSE:.6f} MAE: {MAE:.6f} R²: {R2:.6f}".format(
                        MSE=tm.get('MSE', float('nan')),
                        RMSE=tm.get('RMSE', float('nan')),
                        MAE=tm.get('MAE', float('nan')),
                        R2=tm.get('R\u00B2', tm.get('R2', float('nan')))
                    )
                )
            if 'val' in epoch_metrics and epoch_metrics['val']:
                vm = epoch_metrics['val']
                log_parts.append(
                    "Val MSE: {MSE:.6f} RMSE: {RMSE:.6f} MAE: {MAE:.6f} R²: {R2:.6f}".format(
                        MSE=vm.get('MSE', float('nan')),
                        RMSE=vm.get('RMSE', float('nan')),
                        MAE=vm.get('MAE', float('nan')),
                        R2=vm.get('R\u00B2', vm.get('R2', float('nan')))
                    )
                )
            tqdm.write(" | ".join(log_parts))
        
        # Print detailed info every 5 epochs or at the start
        if (epoch + 1) % 5 == 0 or epoch == 0:
            tqdm.write(f'\nEpoch [{epoch+1}/{num_epochs}]')
            tqdm.write(f'  Train Loss: {train_loss:.6f}')
            tqdm.write(f'  Val Loss: {val_loss:.6f}')
            tqdm.write(f'  Learning Rate: {current_lr:.6f}')
            tqdm.write(f'  Best Val Loss: {early_stopping.best_loss:.6f} (at epoch {early_stopping.best_epoch + 1})')
            if early_stopping.counter > 0:
                tqdm.write(f'  Early Stop Counter: {early_stopping.counter}/{early_stopping.patience}')

        history_record = {
            'epoch': epoch + 1,
            'train_loss': float(train_loss),
            'val_loss': float(val_loss),
            'learning_rate': float(current_lr),
            'train_metrics': epoch_metrics.get('train') if epoch_metrics else {},
            'val_metrics': epoch_metrics.get('val') if epoch_metrics else {},
        }
        epoch_history.append(history_record)
        
        # Early stopping check
        if should_stop:
            break
    
    epoch_pbar.close()
    
    # Restore best model weights
    early_stopping.restore(model)
    
    early_stopping.history = epoch_history
    model.training_history = epoch_history

    tqdm.write('\nTraining completed!')
    tqdm.write(f'  Best validation loss: {early_stopping.best_loss:.6f} at epoch {early_stopping.best_epoch + 1}')
    tqdm.write(f'  Total epochs trained: {len(train_losses)}')
    
    return train_losses, val_losses, early_stopping


def evaluate_model(model, test_loader, device='cpu', forward_fn=None, show_progress=True):
    """
    Evaluate model performance on test set.
    
    Parameters:
    -----------
    model : torch.nn.Module
        Model to evaluate
    test_loader : DataLoader
        Test data loader
    device : str
        Device to evaluate on ('cpu' or 'cuda')
    forward_fn : callable, optional
        Custom forward function for models with special inputs.
        If None, uses standard model(batch_X).
    show_progress : bool
        Whether to show the evaluation progress bar.
        
    Returns:
    --------
    metrics : dict
        Dictionary with MSE, RMSE, MAE, R²
    y_true : numpy array
        True SOC values
    y_pred : numpy array
        Predicted SOC values
    """
    model.eval()
    y_true = []
    y_pred = []
    
    eval_pbar = tqdm(test_loader, desc='Evaluating', unit='batch', disable=not show_progress)
    
    with torch.no_grad():
        for batch_data in eval_pbar:
            if forward_fn is not None:
                # Custom forward function
                batch_X, batch_y, *extra_data = batch_data
                batch_X = batch_X.to(device)
                batch_y = batch_y.to(device)
                extra_data = [d.to(device) for d in extra_data]
                
                outputs = forward_fn(model, batch_X, *extra_data)
            else:
                # Standard forward pass
                batch_X, batch_y = batch_data
                batch_X = batch_X.to(device)
                batch_y = batch_y.to(device)
                outputs = model(batch_X)
            
            # Handle outputs that might be NaN or inf
            outputs_np = outputs.cpu().numpy()
            # Replace NaN with median of valid predictions, or 0.5 if all are NaN
            if np.any(np.isnan(outputs_np)):
                valid_outputs = outputs_np[~np.isnan(outputs_np)]
                replacement = np.median(valid_outputs) if len(valid_outputs) > 0 else 0.5
                outputs_np = np.nan_to_num(outputs_np, nan=replacement)
            
            # Clamp to valid SOC range [0, 1]
            outputs_np = np.clip(outputs_np, 0.0, 1.0)
            
            y_pred.extend(outputs_np.flatten())
            y_true.extend(batch_y.cpu().numpy().flatten())
    
    eval_pbar.close()
    
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Remove NaN values (in case of invalid data or model outputs)
    valid_mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    if not np.all(valid_mask):
        n_invalid = np.sum(~valid_mask)
        print(f"   Warning: Found {n_invalid} NaN values ({n_invalid/len(y_true)*100:.2f}%), removing them from evaluation")
        y_true = y_true[valid_mask]
        y_pred = y_pred[valid_mask]
    
    if len(y_true) == 0:
        raise ValueError("No valid predictions after removing NaN values. "
                        "This may indicate a model training issue or data quality problem.")
    
    # Final validation: ensure no inf values
    if np.any(np.isinf(y_true)) or np.any(np.isinf(y_pred)):
        print(f"   Warning: Found inf values, replacing with finite values")
        y_true = np.nan_to_num(y_true, posinf=1.0, neginf=0.0)
        y_pred = np.nan_to_num(y_pred, posinf=1.0, neginf=0.0)
    
    # Calculate metrics
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    metrics = {
        'MSE': float(mse),
        'RMSE': float(rmse),
        'MAE': float(mae),
        'R²': float(r2)
    }
    
    return metrics, y_true, y_pred


def plot_training_history(train_losses, val_losses, train_loader, val_loader, model, device,
                          model_name, dataset_name, forward_fn=None):
    """
    Plot training history (loss and MAE over epochs).
    
    Parameters:
    -----------
    train_losses : list
        Training losses per epoch
    val_losses : list
        Validation losses per epoch
    train_loader : DataLoader
        Training data loader (for computing MAE history)
    val_loader : DataLoader
        Validation data loader (for computing MAE history)
    model : torch.nn.Module
        Trained model
    device : str
        Device used for training
    model_name : str
        Model name for file naming
    dataset_name : str
        Dataset name for file naming
    forward_fn : callable, optional
        Custom forward function for models with special inputs.
        
    Returns:
    --------
    str : Path to saved plot file
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot loss history
    axes[0].plot(train_losses, label='Train Loss')
    axes[0].plot(val_losses, label='Validation Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss (MSE)')
    axes[0].set_title('Training History - Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Calculate MAE for training history (accumulate all predictions first)
    train_preds = []
    train_targets = []
    val_preds = []
    val_targets = []
    model.eval()
    with torch.no_grad():
        for batch_data in train_loader:
            if forward_fn is not None:
                batch_X, batch_y, *extra_data = batch_data
                batch_X = batch_X.to(device)
                batch_y = batch_y.to(device)
                extra_data = [d.to(device) for d in extra_data]
                outputs = forward_fn(model, batch_X, *extra_data)
            else:
                batch_X, batch_y = batch_data
                batch_X = batch_X.to(device)
                batch_y = batch_y.to(device)
                outputs = model(batch_X)
            # Ensure outputs are 1D arrays and move to CPU
            outputs_np = outputs.cpu().numpy()
            targets_np = batch_y.cpu().numpy()
            # Handle scalar arrays (when batch size is 1 and output is squeezed)
            if outputs_np.ndim == 0:
                outputs_np = np.array([outputs_np.item()])
            if targets_np.ndim == 0:
                targets_np = np.array([targets_np.item()])
            train_preds.extend(outputs_np.flatten())
            train_targets.extend(targets_np.flatten())
        
        for batch_data in val_loader:
            if forward_fn is not None:
                batch_X, batch_y, *extra_data = batch_data
                batch_X = batch_X.to(device)
                batch_y = batch_y.to(device)
                extra_data = [d.to(device) for d in extra_data]
                outputs = forward_fn(model, batch_X, *extra_data)
            else:
                batch_X, batch_y = batch_data
                batch_X = batch_X.to(device)
                batch_y = batch_y.to(device)
                outputs = model(batch_X)
            # Ensure outputs are 1D arrays and move to CPU
            outputs_np = outputs.cpu().numpy()
            targets_np = batch_y.cpu().numpy()
            # Handle scalar arrays (when batch size is 1 and output is squeezed)
            if outputs_np.ndim == 0:
                outputs_np = np.array([outputs_np.item()])
            if targets_np.ndim == 0:
                targets_np = np.array([targets_np.item()])
            val_preds.extend(outputs_np.flatten())
            val_targets.extend(targets_np.flatten())
    
    # Calculate single MAE value for current model state
    train_mae = mean_absolute_error(train_targets, train_preds)
    val_mae = mean_absolute_error(val_targets, val_preds)
    
    # For plotting, we show the final MAE (since we don't have per-epoch MAE history)
    # We'll just show the loss history which we have per epoch
    axes[1].axhline(y=train_mae, label=f'Train MAE: {train_mae:.6f}', linestyle='--', color='blue')
    axes[1].axhline(y=val_mae, label=f'Validation MAE: {val_mae:.6f}', linestyle='--', color='orange')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('MAE')
    axes[1].set_title('Training History - MAE')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    # Create model and dataset-specific results folder
    results_dir = f'results/{model_name}/{dataset_name}'
    os.makedirs(results_dir, exist_ok=True)
    history_plot = f'{results_dir}/training_history.png'
    plt.savefig(history_plot, dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    return history_plot


def save_metrics(metrics, args, early_stopping, train_losses, model_name, 
                 hyperparams_dict=None):
    """
    Save evaluation metrics to JSON and text files.
    
    Parameters:
    -----------
    metrics : dict
        Dictionary with evaluation metrics
    args : argparse.Namespace
        Command line arguments
    early_stopping : EarlyStopping
        Early stopping object
    train_losses : list
        Training losses per epoch
    model_name : str
        Model name for file naming
    hyperparams_dict : dict, optional
        Dictionary with hyperparameters to save. If None, extracts from args.
        
    Returns:
    --------
    metrics_file : str
        Path to JSON metrics file
    metrics_txt_file : str
        Path to text metrics file
    """
    # Create model and dataset-specific results folder
    results_dir = f'results/{model_name}/{args.dataset}'
    os.makedirs(results_dir, exist_ok=True)
    
    # Save metrics to JSON (convert R² to R2 for JSON compatibility)
    metrics_file = f'{results_dir}/evaluation_metrics.json'
    json_metrics = metrics.copy()
    if 'R²' in json_metrics:
        json_metrics['R2'] = json_metrics.pop('R²')
    with open(metrics_file, 'w', encoding='utf-8') as f:
        json.dump(json_metrics, f, indent=4)
    
    # Save metrics to text file
    metrics_txt_file = f'{results_dir}/evaluation_metrics.txt'
    with open(metrics_txt_file, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write(f"{model_name.replace('_', ' ').title()} Model - Evaluation Metrics\n")
        f.write("=" * 60 + "\n\n")
        f.write("Test Set Performance:\n")
        f.write("-" * 60 + "\n")
        f.write(f"Mean Squared Error (MSE):     {metrics['MSE']:.6f}\n")
        f.write(f"Root Mean Squared Error (RMSE): {metrics['RMSE']:.6f}\n")
        f.write(f"Mean Absolute Error (MAE):    {metrics['MAE']:.6f}\n")
        f.write(f"Coefficient of Determination (R²): {metrics['R²']:.6f}\n")
        f.write("-" * 60 + "\n\n")
        f.write(f"Model trained on: {args.dataset} dataset\n")
        f.write(f"Hyperparameters:\n")
        
        if hyperparams_dict is None:
            # Extract hyperparameters from args
            hyperparams_dict = {}
            for key in ['window_size', 'batch_size', 'learning_rate', 
                       'hidden_size', 'num_layers', 'dropout', 'd_model', 
                       'nhead', 'dim_feedforward']:
                if hasattr(args, key):
                    hyperparams_dict[key] = getattr(args, key)
        
        for key, value in hyperparams_dict.items():
            f.write(f"  {key}: {value}\n")
        
        f.write(f"Best validation loss: {early_stopping.best_loss:.6f} at epoch {early_stopping.best_epoch + 1}\n")
        f.write(f"Total epochs trained: {len(train_losses)}\n")
    
    return metrics_file, metrics_txt_file


def aggregate_per_battery_metrics(per_battery_metrics):
    """
    Aggregate per-battery metrics into mean and standard deviation.
    
    Parameters:
    -----------
    per_battery_metrics : list of dict
        List containing metric dictionaries for each battery
    
    Returns:
    --------
    dict
        Dictionary with keys 'mean' and 'std', each mapping to metric dictionaries.
    """
    if not per_battery_metrics:
        return {'mean': {}, 'std': {}}
    
    metric_names = per_battery_metrics[0].keys()
    means = {}
    stds = {}
    
    for metric_name in metric_names:
        values = [metrics[metric_name] for metrics in per_battery_metrics if metric_name in metrics]
        if not values:
            continue
        means[metric_name] = float(np.mean(values))
        stds[metric_name] = float(np.std(values, ddof=0))
    
    return {'mean': means, 'std': stds}


def evaluate_battery_loaders(model, battery_loaders, device='cpu', forward_fn=None):
    """
    Evaluate a model on multiple battery-specific loaders.
    
    Parameters:
    -----------
    model : torch.nn.Module
        Trained model
    battery_loaders : list of tuples
        Each tuple contains (battery_id, DataLoader)
    device : str
        Device to run evaluation on
    forward_fn : callable, optional
        Custom forward function
    
    Returns:
    --------
    list of dict
        Each dict contains battery_id, metrics, y_true, y_pred
    """
    results = []
    for battery_id, loader in battery_loaders:
        metrics, y_true, y_pred = evaluate_model(
            model, loader, device=device, forward_fn=forward_fn, show_progress=False
        )
        results.append({
            'battery_id': battery_id,
            'metrics': metrics,
            'y_true': y_true,
            'y_pred': y_pred
        })
    return results


def save_per_battery_metrics(results_dir, split_name, battery_results):
    """
    Save per-battery metrics into a CSV file for a given data split.
    
    Parameters:
    -----------
    results_dir : str
        Base results directory
    split_name : str
        Split identifier (e.g., 'val', 'test1', 'test2')
    battery_results : list of dict
        Output from evaluate_battery_loaders
    
    Returns:
    --------
    str or None
        Path to the saved CSV file, or None if no results were provided.
    """
    if not battery_results:
        return None
    
    rows = []
    for result in battery_results:
        row = {'battery_id': result['battery_id']}
        row.update(result['metrics'])
        rows.append(row)
    
    split_dir = os.path.join(results_dir, split_name)
    os.makedirs(split_dir, exist_ok=True)
    metrics_path = os.path.join(split_dir, f'{split_name}_metrics.csv')
    pd.DataFrame(rows).to_csv(metrics_path, index=False)
    return metrics_path


def save_per_battery_outputs(results_dir, split_name, battery_results, model_label):
    """
    Save predictions and plots for each battery in a split.
    
    Parameters:
    -----------
    results_dir : str
        Base results directory
    split_name : str
        Split identifier (e.g., 'val', 'test1', 'test2')
    battery_results : list of dict
        Output from evaluate_battery_loaders
    model_label : str
        Label to use in plot titles
    """
    for result in battery_results:
        battery_id = result['battery_id']
        split_dir = os.path.join(results_dir, split_name, battery_id)
        os.makedirs(split_dir, exist_ok=True)
        
        predictions_df = pd.DataFrame({
            'sample_index': np.arange(len(result['y_true'])),
            'true_soc': result['y_true'],
            'predicted_soc': result['y_pred']
        })
        predictions_path = os.path.join(split_dir, 'predictions.csv')
        predictions_df.to_csv(predictions_path, index=False)
        
        fig = plot_predictions(
            result['y_true'],
            result['y_pred'],
            f"{model_label} - {split_name} - {battery_id}"
        )
        plot_path = os.path.join(split_dir, 'results.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close(fig)


def update_metrics_summary(results_dir, metrics_row):
    """
    Append a metrics summary row to the consolidated CSV for an experiment.
    
    Parameters:
    -----------
    results_dir : str
        Base results directory
    metrics_row : dict
        Dictionary containing summary metrics to save
    
    Returns:
    --------
    str
        Path to the metrics summary CSV.
    """
    summary_path = os.path.join(results_dir, 'metrics_summary.csv')
    summary_df = pd.DataFrame([metrics_row])
    
    if os.path.exists(summary_path):
        existing = pd.read_csv(summary_path)
        summary_df = pd.concat([existing, summary_df], ignore_index=True)
    
    summary_df.to_csv(summary_path, index=False)
    return summary_path


def scale_sequence_data(X, scaler=None, fit=False):
    """
    Scale sequence data (samples, timesteps, features) using StandardScaler.
    
    Parameters:
    -----------
    X : numpy array
        Input sequence data
    scaler : StandardScaler, optional
        Existing scaler to apply. If None and fit is True, a new scaler is created.
    fit : bool
        Whether to fit the scaler on the provided data
    
    Returns:
    --------
    tuple
        (scaled_data, scaler)
    """
    if X.size == 0:
        return X, scaler
    
    n_samples, n_timesteps, n_features = X.shape
    X_reshaped = X.reshape(-1, n_features)
    
    if scaler is None:
        scaler = StandardScaler()
    
    if fit:
        X_scaled = scaler.fit_transform(X_reshaped)
    else:
        X_scaled = scaler.transform(X_reshaped)
    
    return X_scaled.reshape(n_samples, n_timesteps, n_features), scaler


def build_sequence_loaders_from_splits(sequence_data, batch_size, dataset_cls, loader_kwargs=None):
    """
    Build dataloaders and battery-specific loaders from prepared sequence splits.
    
    Parameters:
    -----------
    sequence_data : dict
        Output from prepare_braatz_sequence_data
    batch_size : int
        Batch size for DataLoaders
    dataset_cls : torch.utils.data.Dataset subclass
        Dataset class accepting (X, y) inputs
    
    Returns:
    --------
    dict
        Dictionary containing loaders, scaler, and metadata.
    """
    train_X = sequence_data['train']['X']
    train_y = sequence_data['train']['y']
    
    train_X_scaled, scaler = scale_sequence_data(train_X, fit=True)
    sequence_data['train']['X'] = train_X_scaled
    
    # Update train battery entries
    for entry in sequence_data['train']['batteries']:
        entry['X'], _ = scale_sequence_data(entry['X'], scaler=scaler, fit=False)
    
    def _scale_entries(entries):
        scaled_entries = []
        for entry in entries:
            if entry['X'].size == 0:
                continue
            entry['X'], _ = scale_sequence_data(entry['X'], scaler=scaler, fit=False)
            scaled_entries.append(entry)
        return scaled_entries
    
    sequence_data['val'] = _scale_entries(sequence_data['val'])
    sequence_data['test1'] = _scale_entries(sequence_data['test1'])
    sequence_data['test2'] = _scale_entries(sequence_data['test2'])
    
    if not sequence_data['val']:
        raise ValueError("Validation split contains no valid sequences after preprocessing.")
    
    def _combine(entries):
        X = np.concatenate([entry['X'] for entry in entries], axis=0)
        y = np.concatenate([entry['y'] for entry in entries], axis=0)
        return X, y
    
    val_X, val_y = _combine(sequence_data['val'])
    
    train_dataset = dataset_cls(sequence_data['train']['X'], train_y)
    val_dataset = dataset_cls(val_X, val_y)
    
    loader_kwargs = loader_kwargs or {}

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        **loader_kwargs,
    )
    train_eval_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,
        **loader_kwargs,
    )
    
    def _create_battery_loaders(entries):
        loaders = []
        for entry in entries:
            dataset = dataset_cls(entry['X'], entry['y'])
            loader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=False,
                **loader_kwargs,
            )
            loaders.append((entry['battery_id'], loader))
        return loaders
    
    val_battery_loaders = _create_battery_loaders(sequence_data['val'])
    test1_battery_loaders = _create_battery_loaders(sequence_data['test1'])
    test2_battery_loaders = _create_battery_loaders(sequence_data['test2'])
    
    split_summary = {
        'train_sequences': int(sequence_data['train']['X'].shape[0]),
        'val_sequences': int(val_X.shape[0]),
        'test1_sequences': int(sum(entry['X'].shape[0] for entry in sequence_data['test1'])),
        'test2_sequences': int(sum(entry['X'].shape[0] for entry in sequence_data['test2'])),
        'val_batteries': [entry['battery_id'] for entry in sequence_data['val']],
        'test1_batteries': [entry['battery_id'] for entry in sequence_data['test1']],
        'test2_batteries': [entry['battery_id'] for entry in sequence_data['test2']],
    }
    
    return {
        'scaler': scaler,
        'train_loader': train_loader,
        'val_loader': val_loader,
        'train_eval_loader': train_eval_loader,
        'val_battery_loaders': val_battery_loaders,
        'test1_battery_loaders': test1_battery_loaders,
        'test2_battery_loaders': test2_battery_loaders,
        'split_summary': split_summary,
    }

