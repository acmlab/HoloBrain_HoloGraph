## Explore brain-inspired machine intelligencefor connecting dots on graphs throughholographic blueprint of oscillatorysynchronizat

```plaintext
HoloBrain_HoloGraph/
 ├─ Holobrain.py                  # Script for computing Holobrain (CFC)
 ├─ source/
 │   ├─ data/
 │   │   ├─ create_dataset.py    
 │   │   └─ dataset.py            # Data loading for different brain data
 │   ├─ modules/
 │   │   ├─ GST.py                # GST module (Graph Sattering Transform)
 │   │   └─ kuramoto_solver.py    # Kuramoto solver for oscillator synchronization
 │   ├─ holograph_holobrain.py                  # The main HoloGraph/HoloBrain model
 │   └─ utils.py                  
 ├─ train_brain.py                # Script for brain data
 ├─ train_cluster.py              # Script for unsupervised clustering
 └─ train_node.py                 # Script for node-level prediction
```
---

## ⚙️ Installation

1. **Create environment**

   ```bash
   conda create -n holobrain python=3.10 -y
   conda activate holobrain
   ```

2. **Install PyTorch**

   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **(Optional) Configure Accelerate**

   ```bash
   accelerate config
   ```


---

## 📂 Data

The script uses:

```python
from source.data.create_dataset import create_dataset
dataset = create_dataset(args.data)
```

* Supported datasets are defined in your `create_dataset` implementation.
* Example: `"Cora"`, `"Wisconsin"`,`"HCP-YA"`.
* Each dataset must yield tuples of the form:

  ```python
  (features, adjacency_matrix, target)
  ```

* Arrange the brain data in five folds. For each fold, `train/` holds four folds and `test/` holds the remaining one:

  ```plaintext
  Dataset/
  ├── HCP-A/
  │   ├── fold1/
  │   │   ├── train/
  │   │   └── test/
  │   ├── fold2/
  │   │   ├── train/
  │   │   └── test/
  │   ├── fold3/
  │   │   ├── train/
  │   │   └── test/
  │   ├── fold4/
  │   │   ├── train/
  │   │   └── test/
  │   └── fold5/
  │       ├── train/
  │       └── test/
  ├── HCP-YA/
  │   └── ...            # same structure
  ├── ...
  └── PPMI/
      └── ...            # same structure
  ```

* Each `train/` and `test/` folder contains the data folder that `create_dataset` reads, for example:

  ```plaintext
  Dataset/HCP-A/fold1/train/
  └── HCP-A-SC_FC/
      ├── AAL_116/
      │   └── BOLD/      # time series
      └── ALL_SC/        # structural connectivity

  Dataset/HCP-YA/fold1/train/
  └── HCP-YA-SC_FC/
      ├── AAL_116/
      │   └── BOLD/      # time series
      └── HCP-YA-SC/     # structural connectivity
  ```

---

## 🚀 Running

### Homophilic graphs (e.g., Cora)

For homophilic graphs such as the Planetoid dataset Cora, you can run:

```bash
python train_node.py \
  --data Cora \
  --lr 0.0005 \
  --ch 1024 \
  --Q 8 \
  --homo True \
  --L 3 \
  --weight_decay 0.01 \
  --dropout 0.5 \
  --use_scheduler False
```

### Heterophilic graphs (e.g., Wisconsin)

For heterophilic graphs, you can run:

```bash
python train_node.py \
  --data Wisconsin \
  --lr 0.001 \
  --ch 256 \
  --Q 12 \
  --homo False \
  --L 1 \
  --weight_decay 0.001 \
  --dropout 0.5 \
  --use_scheduler False
```

### Single-GPU / CPU

```bash
# train on four folds (Dataset/ is in the same folder as train_brain.py)
cd Dataset/HCP-YA/fold1/train
python ../../../../train_brain.py --L 2 --N 4 --batchsize 64 --Q 8 --h 256 --epochs 200 --data HCP-YA --num_class 7 --gpu 0

# test the saved model on the held-out fold
cd ../test
python ../../../../test_brain.py --L 2 --N 4 --batchsize 64 --Q 8 --h 256 --data HCP-YA --num_class 7 --model ../train/model.pth
```

Repeat for `fold2` to `fold5`.

### Key Arguments

* **Training**:
  `--epochs`, `--lr`, `--ema_decay`, `--warmup_iters`, `--batchsize`, `--num_workers`
* **Data/Model**:
  `--data`, `--num_nodes`, `--feature_dim`, `--num_class`,
  `--L` (# solvers), `--Q` (# time steps), `--N` (oscillator dim), `--h` (hidden dim)

For full list:

```bash
python train_brain.py -h
```

---

## 📊 Training Details

* **Cross-validation**: 5-fold (default).
* **Optimization**: Adam + linear warmup scheduler.
* **EMA**: model weights updated with decay factor (`--ema_decay`).
* **Metrics**: Accuracy, Precision, Recall, F1 (weighted).

At the end of training:

* **Best metrics per fold** are logged.
* **Average results across folds** are reported.

---
