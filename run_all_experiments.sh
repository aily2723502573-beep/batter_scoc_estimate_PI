#!/bin/bash

# Comprehensive Experiment Runner - Tests all hyperparameter combinations
# Each command includes all hyperparameters together

echo "Starting comprehensive experiments..."
echo "Testing all hyperparameter combinations"

# Datasets
DATASETS=("B0005" "B0006" "B0007")

# Run GRU Baseline
for dataset in "${DATASETS[@]}"; do
    echo "Running GRU on $dataset..."
    
    # Different hyperparameter combinations
    python src/train_gru_baseline.py --dataset "$dataset" --window_size 30 --hidden_size 64 --num_layers 2 --dropout 0.2 --learning_rate 0.001 --batch_size 64
    python src/train_gru_baseline.py --dataset "$dataset" --window_size 50 --hidden_size 128 --num_layers 2 --dropout 0.2 --learning_rate 0.001 --batch_size 64
    python src/train_gru_baseline.py --dataset "$dataset" --window_size 70 --hidden_size 256 --num_layers 3 --dropout 0.3 --learning_rate 0.0001 --batch_size 32
    python src/train_gru_baseline.py --dataset "$dataset" --window_size 50 --hidden_size 64 --num_layers 1 --dropout 0.1 --learning_rate 0.01 --batch_size 128
    python src/train_gru_baseline.py --dataset "$dataset" --window_size 30 --hidden_size 256 --num_layers 3 --dropout 0.1 --learning_rate 0.001 --batch_size 64
    python src/train_gru_baseline.py --dataset "$dataset" --window_size 70 --hidden_size 128 --num_layers 1 --dropout 0.3 --learning_rate 0.0001 --batch_size 128
done

# Run LSTM Baseline
for dataset in "${DATASETS[@]}"; do
    echo "Running LSTM on $dataset..."
    
    python src/train_lstm_baseline.py --dataset "$dataset" --window_size 30 --hidden_size 64 --num_layers 2 --dropout 0.2 --learning_rate 0.001 --batch_size 64
    python src/train_lstm_baseline.py --dataset "$dataset" --window_size 50 --hidden_size 128 --num_layers 2 --dropout 0.2 --learning_rate 0.001 --batch_size 64
    python src/train_lstm_baseline.py --dataset "$dataset" --window_size 70 --hidden_size 256 --num_layers 3 --dropout 0.3 --learning_rate 0.0001 --batch_size 32
    python src/train_lstm_baseline.py --dataset "$dataset" --window_size 50 --hidden_size 64 --num_layers 1 --dropout 0.1 --learning_rate 0.01 --batch_size 128
    python src/train_lstm_baseline.py --dataset "$dataset" --window_size 30 --hidden_size 256 --num_layers 3 --dropout 0.1 --learning_rate 0.001 --batch_size 64
    python src/train_lstm_baseline.py --dataset "$dataset" --window_size 70 --hidden_size 128 --num_layers 1 --dropout 0.3 --learning_rate 0.0001 --batch_size 128
done

# Run Transformer Baseline
for dataset in "${DATASETS[@]}"; do
    echo "Running Transformer on $dataset..."
    
    python src/train_transformer_baseline.py --dataset "$dataset" --window_size 30 --d_model 64 --nhead 4 --num_layers 2 --dim_feedforward 256 --dropout 0.2 --learning_rate 0.001 --batch_size 64
    python src/train_transformer_baseline.py --dataset "$dataset" --window_size 50 --d_model 128 --nhead 8 --num_layers 2 --dim_feedforward 512 --dropout 0.2 --learning_rate 0.001 --batch_size 64
    python src/train_transformer_baseline.py --dataset "$dataset" --window_size 70 --d_model 256 --nhead 16 --num_layers 3 --dim_feedforward 1024 --dropout 0.3 --learning_rate 0.0001 --batch_size 32
    python src/train_transformer_baseline.py --dataset "$dataset" --window_size 50 --d_model 64 --nhead 4 --num_layers 1 --dim_feedforward 256 --dropout 0.1 --learning_rate 0.01 --batch_size 128
    python src/train_transformer_baseline.py --dataset "$dataset" --window_size 30 --d_model 256 --nhead 8 --num_layers 3 --dim_feedforward 512 --dropout 0.1 --learning_rate 0.001 --batch_size 64
    python src/train_transformer_baseline.py --dataset "$dataset" --window_size 70 --d_model 128 --nhead 16 --num_layers 1 --dim_feedforward 1024 --dropout 0.3 --learning_rate 0.0001 --batch_size 128
done

# Run CNN-Transformer Baseline
for dataset in "${DATASETS[@]}"; do
    echo "Running CNN-Transformer on $dataset..."
    
    python src/train_cnn_transformer_baseline.py --dataset "$dataset" --window_size 30 --d_model 64 --nhead 4 --num_layers 2 --dim_feedforward 256 --dropout 0.2 --learning_rate 0.001 --batch_size 64
    python src/train_cnn_transformer_baseline.py --dataset "$dataset" --window_size 50 --d_model 128 --nhead 8 --num_layers 2 --dim_feedforward 512 --dropout 0.2 --learning_rate 0.001 --batch_size 64
    python src/train_cnn_transformer_baseline.py --dataset "$dataset" --window_size 70 --d_model 256 --nhead 16 --num_layers 3 --dim_feedforward 1024 --dropout 0.3 --learning_rate 0.0001 --batch_size 32
    python src/train_cnn_transformer_baseline.py --dataset "$dataset" --window_size 50 --d_model 64 --nhead 4 --num_layers 1 --dim_feedforward 256 --dropout 0.1 --learning_rate 0.01 --batch_size 128
    python src/train_cnn_transformer_baseline.py --dataset "$dataset" --window_size 30 --d_model 256 --nhead 8 --num_layers 3 --dim_feedforward 512 --dropout 0.1 --learning_rate 0.001 --batch_size 64
    python src/train_cnn_transformer_baseline.py --dataset "$dataset" --window_size 70 --d_model 128 --nhead 16 --num_layers 1 --dim_feedforward 1024 --dropout 0.3 --learning_rate 0.0001 --batch_size 128
done

# Run PI-Transformer
for dataset in "${DATASETS[@]}"; do
    echo "Running PI-Transformer on $dataset..."
    
    python src/train_pi_transformer.py --dataset "$dataset" --window_size 30 --d_model 64 --nhead 4 --num_layers 2 --dim_feedforward 256 --dropout 0.2 --learning_rate 0.001 --batch_size 64 --weight_decay 1e-5
    python src/train_pi_transformer.py --dataset "$dataset" --window_size 50 --d_model 128 --nhead 8 --num_layers 2 --dim_feedforward 512 --dropout 0.2 --learning_rate 0.001 --batch_size 64 --weight_decay 1e-5
    python src/train_pi_transformer.py --dataset "$dataset" --window_size 70 --d_model 256 --nhead 16 --num_layers 3 --dim_feedforward 1024 --dropout 0.3 --learning_rate 0.0001 --batch_size 32 --weight_decay 1e-6
    python src/train_pi_transformer.py --dataset "$dataset" --window_size 50 --d_model 64 --nhead 4 --num_layers 1 --dim_feedforward 256 --dropout 0.1 --learning_rate 0.01 --batch_size 128 --weight_decay 1e-4
    python src/train_pi_transformer.py --dataset "$dataset" --window_size 30 --d_model 256 --nhead 8 --num_layers 3 --dim_feedforward 512 --dropout 0.1 --learning_rate 0.001 --batch_size 64 --weight_decay 1e-5
    python src/train_pi_transformer.py --dataset "$dataset" --window_size 70 --d_model 128 --nhead 16 --num_layers 1 --dim_feedforward 1024 --dropout 0.3 --learning_rate 0.0001 --batch_size 128 --weight_decay 1e-6
done

# Run EKF Baseline
for dataset in "${DATASETS[@]}"; do
    echo "Running EKF on $dataset..."
    
    python src/train_ekf_baseline.py --dataset "$dataset" --process_noise 1e-6 --measurement_noise 1e-3 --ocv_poly_degree 5
    python src/train_ekf_baseline.py --dataset "$dataset" --process_noise 1e-5 --measurement_noise 1e-3 --ocv_poly_degree 5
    python src/train_ekf_baseline.py --dataset "$dataset" --process_noise 1e-4 --measurement_noise 1e-2 --ocv_poly_degree 7
    python src/train_ekf_baseline.py --dataset "$dataset" --process_noise 1e-5 --measurement_noise 1e-4 --ocv_poly_degree 3
    python src/train_ekf_baseline.py --dataset "$dataset" --process_noise 1e-6 --measurement_noise 1e-2 --ocv_poly_degree 5
    python src/train_ekf_baseline.py --dataset "$dataset" --process_noise 1e-4 --measurement_noise 1e-3 --ocv_poly_degree 3
done

echo "All experiments completed!"
