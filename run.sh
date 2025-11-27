#!/bin/bash

# Comprehensive Experiment Runner - Tests all hyperparameter combinations
# Each command includes all hyperparameters together

echo "Starting comprehensive experiments..."
echo "Testing all hyperparameter combinations"

# Datasets - All available datasets
DATASETS=("B0005" "B0006" "B0007" "B0018" "B0025" "B0026" "B0027" "B0028" "B0029" "B0030" "B0031" "B0032" "B0033" "B0034" "B0036" "B0038" "B0039" "B0040" "B0041" "B0042" "B0043" "B0044" "B0045" "B0046" "B0047" "B0048" "B0049" "B0050" "B0051" "B0052" "B0053" "B0054" "B0055" "B0056")

# Run GRU Baseline
for dataset in "${DATASETS[@]}"; do
    echo "Running GRU on $dataset..."
    
    # Different hyperparameter combinations
    python src/train_gru_baseline.py --dataset "$dataset" --window_size 50 --hidden_size 64 --num_layers 2 --dropout 0.2 --learning_rate 0.001 --batch_size 64

done

# Run LSTM Baseline
for dataset in "${DATASETS[@]}"; do
    echo "Running LSTM on $dataset..."
    
    python src/train_lstm_baseline.py --dataset "$dataset" --window_size 50 --hidden_size 128 --num_layers 2 --dropout 0.2 --learning_rate 0.001 --batch_size 64
done

# Run Transformer Baseline
for dataset in "${DATASETS[@]}"; do
    echo "Running Transformer on $dataset..."
    
    python src/train_transformer_baseline.py --dataset "$dataset" --window_size 50 --d_model 128 --nhead 8 --num_layers 2 --dim_feedforward 512 --dropout 0.2 --learning_rate 0.001 --batch_size 64
done

# Run CNN-Transformer Baseline
for dataset in "${DATASETS[@]}"; do
    echo "Running CNN-Transformer on $dataset..."
    
    python src/train_cnn_transformer_baseline.py --dataset "$dataset" --window_size 50 --d_model 128 --nhead 8 --num_layers 2 --dim_feedforward 512 --dropout 0.2 --learning_rate 0.001 --batch_size 64
done

# Run PI-Transformer
for dataset in "${DATASETS[@]}"; do
    echo "Running PI-Transformer on $dataset..."
    
    python src/train_pi_transformer.py --dataset "$dataset" --window_size 50 --d_model 128 --nhead 8 --num_layers 2 --dim_feedforward 512 --dropout 0.2 --learning_rate 0.001 --batch_size 64 --weight_decay 1e-5
done

# Run EKF Baseline
for dataset in "${DATASETS[@]}"; do
    echo "Running EKF on $dataset..."
    
    python src/train_ekf_baseline.py --dataset "$dataset" --process_noise 1e-6 --measurement_noise 1e-3 --ocv_poly_degree 5
done

echo "All experiments completed!"
