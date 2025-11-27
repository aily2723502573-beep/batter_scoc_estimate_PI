# Battery State of Charge (SOC) Prediction

## 📁 Project Structure

```
.
├── data/
│   ├── raw/              # Original NASA .mat files ( batteries samples )
│   └── processed/        # Processed CSV files with SOC values
│                          # - NASA: B0005_soc_data.csv, B0006_soc_data.csv, ...
│                          # - Braatz: Braatz_Batch1_000_detailed.csv, ...
├── src/
│   ├── process_battery_data.py          # Convert .mat to .csv with SOC calculation
│   ├── train_pi_transformer.py          # Physics-Informed Transformer training
│   ├── utils/                            # Shared utility functions
│   │   ├── data_utils.py                 # Data processing utilities (normalize_dataset, find_dataset_file)
│   │   ├── training_utils.py             # Training loop and metrics
│   └── verify_processed_data.py         # Verify processed data quality
├── models/               # Saved trained models (.pth files)
├── results/              # Training outputs organized by model and dataset
│   └── {model_name}/
│       └── {dataset_name}/               # Results for each model-dataset combination
├── run_quick_experiments.sh      # Quick experiments with defaults
├── run_all_experiments.sh        # Comprehensive hyperparameter grid search
└── README.md             # This file
```

## 🚀 Quick Start

### 1. Environment Setup

Install all dependencies using pip:

```bash
pip install -r requirements.txt
```

### 2. Data Processing

Process all NASA battery `.mat` files into CSV format:

```bash
python src/process_battery_data.py
```

This will:
- Load all `.mat` files from `data/raw/`
- Extract discharge cycles
- Calculate SOC using Coulomb counting (Equation 12)
- Save processed CSV files to `data/processed/`

**Output**: One CSV file per battery (e.g., `B0005_soc_data.csv`) containing:
- `battery_id`: Battery identifier
- `cycle_number`: Discharge cycle number
- `time`: Time in seconds
- `voltage_measured`: Measured voltage (V)
- `current`: Current (A, negative for discharge)
- `temperature`: Temperature (°C)
- `soc`: State of Charge [0, 1]
- `capacity`: Battery capacity (Ah)

### 3. Verify Processed Data

Check the processed data quality:

```bash
python src/verify_processed_data.py
```

### 4. Train Models

#### Option A: Run Individual Models with Custom Hyperparameters

Each command includes all hyperparameters in one line:

**PI-Transformer:**
```bash
python src/train_pi_transformer.py --dataset B0005 --window_size 50 --d_model 128 --nhead 8 --num_layers 2 --dim_feedforward 512 --dropout 0.2 --learning_rate 0.001 --batch_size 64 --weight_decay 1e-5
```

#### Using Braatz Datasets


```bash
# Example: Train PI-Transformer on Braatz dataset
python src/train_pi_transformer.py --dataset Braatz_Batch1_005 --window_size 50 --d_model 128 --nhead 8 --num_layers 2 --dim_feedforward 512 --dropout 0.2 --learning_rate 0.001 --batch_size 64 --weight_decay 1e-5
```

#### Test all models with various hyperparameter combinations:

```bash
bash run_all_experiments.sh
```

#### Option B: Custom Experiment Scripts

You can create custom experiment scripts:

- `run.sh` - Configure your own dataset list (NASA or Braatz)
- `run1.sh` - Example script for Braatz datasets

```bash
# Edit DATASETS array in run.sh or run1.sh, then run:
bash run1.sh
```

**Output**: All results are saved in `results/{model_name}/{dataset_name}/` including:
- Training history plots
- Prediction vs actual plots
- Evaluation metrics (MSE, RMSE, MAE, R²)

## 📊 Dataset Information

### Supported Datasets

#### NASA Battery Dataset
#### Braatz Battery Dataset

SOC is calculated using **Coulomb counting method** (Equation 12 from the paper):

```
SOC_{k+1} = SOC_k + (I_k * Δt) / Q_nom
```
Where:
- `SOC_k`: State of Charge at time k
- `I_k`: Current (negative for discharge, positive for charge)
- `Δt`: Time step (converted from seconds to hours)
- `Q_nom`: Nominal battery capacity (Ah)

**SOC Range**: [0, 1] (normalized fractional form)

## 📈 Available Models

5. **PI-Transformer** (`train_pi_transformer.py`)
   - Physics-Informed Transformer with dual-branch fusion
   - Always uses physics-informed embedding
   - Hyperparameters: `d_model`, `nhead`, `num_layers`, `dim_feedforward`, `dropout`, `weight_decay`
### Common Architecture Details
- **Input**: Historical sequences of V, I, T (configurable window size)
- **Loss Function**: MSE (Mean Squared Error)
- **Optimizer**: Adam (with L2 regularization via `weight_decay` for PI-Transformer)
- **Early Stopping**: Patience = 10 epochs
- **Data Split**: Cycle-based (60% train / 20% val / 20% test) by default

## 📖 Paper Reference

The data processing and model methodology follow:

**A Physics-Guided Transformer for Robust SOC Estimation in Aging Lithium-Ion Batteries**

See `docs/SOC-paper.md` for the complete paper and `docs/DATA_GUIDE.md` for comprehensive data processing documentation.

### Key Equations from Paper

- **Equation 1**: SOC definition as percentage
- **Equation 12**: SOC evolution formula (Coulomb counting)

See the documentation for detailed explanation of the implementation.

## 🔧 Configuration

### Data Processing Parameters
- Default input directory: `data/raw/`
- Default output directory: `data/processed/`
- SOC initial value: 1.0 (100% for discharge cycles)
- SOC range: [0, 1]

### Training Parameters (All Models)
- **Window size**: 50 (default, configurable: 30, 50, 70)
- **Batch size**: 64 (default, configurable: 32, 64, 128)
- **Learning rate**: 0.001 (default, configurable: 0.0001, 0.001, 0.01)
- **Early stopping patience**: 10 epochs
- **Train/Val/Test split**: 60%/20%/20% (cycle-based)

### Model-Specific Hyperparameters

**PI-Transformer Additional:**
- `weight_decay`: 1e-5 (default: 1e-6, 1e-5, 1e-4)
Use command-line arguments to modify any of these parameters.


