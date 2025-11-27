#!/bin/bash

# Comprehensive Experiment Runner - Tests all hyperparameter combinations
# Each command includes all hyperparameters together

echo "Starting comprehensive experiments..."
echo "Testing all hyperparameter combinations"

# Datasets - All Braatz datasets
# "Braatz_Batch1_011" "Braatz_Batch1_012" "Braatz_Batch1_013" "Braatz_Batch1_014" "Braatz_Batch1_015" "Braatz_Batch1_016" "Braatz_Batch1_017" "Braatz_Batch1_018" "Braatz_Batch1_019" "Braatz_Batch1_020" "Braatz_Batch1_021" "Braatz_Batch1_022" "Braatz_Batch1_023" "Braatz_Batch1_024" "Braatz_Batch1_025" "Braatz_Batch1_026" "Braatz_Batch1_027" "Braatz_Batch1_028" "Braatz_Batch1_029" "Braatz_Batch1_030" "Braatz_Batch1_031" "Braatz_Batch1_032" "Braatz_Batch1_033" "Braatz_Batch1_034" "Braatz_Batch1_035" "Braatz_Batch1_036" "Braatz_Batch1_037" "Braatz_Batch1_038" "Braatz_Batch1_039" "Braatz_Batch1_040" "Braatz_Batch1_041" "Braatz_Batch1_042" "Braatz_Batch1_043" "Braatz_Batch1_044" "Braatz_Batch1_045"
DATASETS=("Braatz_Batch1_000" "Braatz_Batch1_001" "Braatz_Batch1_002" "Braatz_Batch1_003" "Braatz_Batch1_004" "Braatz_Batch1_005" "Braatz_Batch1_006" "Braatz_Batch1_007" "Braatz_Batch1_008" "Braatz_Batch1_009" "Braatz_Batch1_010")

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
