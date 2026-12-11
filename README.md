# Deep Learning — Practical Lab Implementations

A collection of five end-to-end Artificial Neural Network experiments implemented in Python using **TensorFlow/Keras** and **Scikit-Learn**, covering multiclass image classification, binary NLP spam filtering, continuous regression, one-hot encoded multiclass classification, and systematic hyperparameter tuning.

---

## Repository Structure

```text
├── experiment_1_mnist_ann.py             # Handwritten Digit Recognition (MNIST)
├── experiment_2_spam_ann.py              # Email/SMS Spam Classification (TF-IDF + ANN)
├── experiment_3_housing_ann.py           # House Price Prediction (California Housing Regression)
├── experiment_4_iris_ann.py              # Multiclass Flower Classification (Iris Dataset)
├── experiment_5_hyperparameters_ann.py   # Architecture & Hyperparameter Tuning (Breast Cancer)
├── ANN_Lab_Experiments_1_to_5_Clean.docx # Complete Formatted Lab Record
└── README.md
```

---

## Experiments Overview & Results

| Exp # | Experiment Title | Dataset | Network Architecture | Loss Function | Key Evaluation Result |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | **Handwritten Digit Recognition** | MNIST (`70,000` images, $28\times28$) | `Flatten(784) → 128 → 64 → 10 (Softmax)` | Sparse Categorical Cross-Entropy | **96.17%** Test Accuracy (`0.9616` Weighted F1) |
| **2** | **Email / SMS Spam Classification** | SMS Spam Collection (`5,572` texts) | `TF-IDF(3000) → 128 → Dropout(0.3) → 64 → 1 (Sigmoid)` | Binary Cross-Entropy | **97.67%** Test Accuracy (`0.96` Spam Precision) |
| **3** | **House Price Prediction** | California Housing (`20,640` samples) | `8 → 64 → 32 → 1 (Linear)` | Mean Squared Error (MSE) | **0.3572** MAE \| **0.5317** RMSE \| **$R^2$ = 0.7842** |
| **4** | **Multiclass Flower Classification** | Iris Dataset (`150` samples) | `4 → 16 → 8 → 3 (Softmax)` | Categorical Cross-Entropy | **96.67%** Test Accuracy (`29/30` correct) |
| **5** | **Hidden Layers & Hyperparameter Study** | Breast Cancer Wisconsin (`569` samples) | `30 → [16 / 64 / 64-32 / 128-64-32] → 1 (Sigmoid)` | Binary Cross-Entropy | **96.49%** Best Test Accuracy (`110/114` correct) |

---

## Experiment Details

### Experiment 1: Handwritten Digit Recognition Using ANN
* **Task:** 10-class image classification (`0–9`).
* **Pipeline:** Unrolls $28 \times 28$ grayscale pixel matrices into 784-dimensional vectors via `Flatten`, passes through two ReLU hidden layers (`128`, `64`), and outputs class probabilities via `Softmax`.
* **Performance:** Achieved **96.17% test accuracy** (`0.1978` test loss) and **96.20% weighted precision** across 10,000 test images after 10 epochs.

### Experiment 2: Email Spam Classification Using ANN
* **Task:** Binary text classification (`Ham` vs. `Spam`).
* **Pipeline:** Extracts top 3,000 unigram features using `TfidfVectorizer(max_features=3000, stop_words='english')`, applies `Dropout(0.3)` to prevent overfitting on sparse text vectors, and outputs spam probability via `Sigmoid`.
* **Performance:** Achieved **97.67% test accuracy** (`0.1154` loss) with **96% precision** on Spam and **98% precision** on Ham.

### Experiment 3: House Price Prediction Using ANN
* **Task:** Continuous target regression (median house value in $\$100,000\text{s}$).
* **Pipeline:** Standardizes 8 numerical housing features (`StandardScaler`), trains a `64 → 32 → 1` network with a linear output layer using `Adam(lr=0.001)` for 50 epochs.
* **Performance:** Achieved **MAE = 0.3572** ($\approx \$35,720$), **MSE = 0.2827**, **RMSE = 0.5317**, and **$R^2 = 0.7842$** ($78.42\%$ variance explained).

### Experiment 4: Multiclass Flower Classification Using ANN
* **Task:** 3-class species classification (`setosa`, `versicolor`, `virginica`).
* **Pipeline:** Applies stratified splitting, `StandardScaler` normalization, and one-hot target encoding (`to_categorical`), trained for 100 epochs (`batch_size=8`).
* **Performance:** Achieved **96.67% test accuracy** (`100%` validation accuracy) with only 243 trainable parameters.

### Experiment 5: Effect of Hidden Layers and Hyperparameters on ANN Performance
* **Task:** Controlled ablation study on binary tumor classification (`malignant` vs. `benign`).
* **Variables Tested:**
  * **Network Depth & Width:** `[16]`, `[64]`, `[64, 32]`, `[128, 64, 32]`, and `[64, 32] + Dropout(0.3)`.
  * **Learning Rates:** `0.1`, `0.01`, `0.001`.
  * **Batch Sizes:** `16`, `32`, `64`.
  * **Training Epochs:** `10`, `30`, `100`.
* **Key Takeaways:**
  * A single 64-neuron layer and a 2-layer network with `Dropout(0.3)` tied for peak test accuracy (**96.49%**), while an unregularized 2-layer network showed mild overfitting (`95.61%`).
  * `lr = 0.001` and `batch_size = 64` yielded the smoothest convergence and highest validation accuracy (`98.90%–100.00%`), whereas `lr = 0.1` overshot local minima.

---

## Tech Stack & Dependencies

* **Language:** Python 3.10+
* **Deep Learning:** TensorFlow / Keras
* **Data Processing & Evaluation:** NumPy, Pandas, Scikit-Learn
* **Visualization:** Matplotlib, Seaborn

---

## Quickstart

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Install dependencies:**
   ```bash
   pip install tensorflow numpy pandas scikit-learn matplotlib seaborn
   ```

3. **Run any experiment:**
   ```bash
   python experiment_1_mnist_ann.py
   ```
