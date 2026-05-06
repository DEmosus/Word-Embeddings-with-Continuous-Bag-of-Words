# 📘 Word Embeddings with CBOW (Continuous Bag of Words)

## 🔷 Project Overview

This project implements the **Continuous Bag of Words (CBOW)** model from scratch using NumPy. The goal is to learn **word embeddings** — dense vector representations of words — by predicting a target word from its surrounding context.

Unlike traditional frequency-based methods, this approach captures **semantic and syntactic relationships** between words.

---

## 🔷 Objectives

- Build a CBOW model from first principles
- Understand how word embeddings are learned
- Implement forward and backward propagation
- Train using batch gradient descent
- Visualize learned embeddings

---

## 🔷 Key Concepts

### 📌 Word Embeddings

A word embedding is a dense vector:

$$
w_i \in \mathbb{R}^N
$$

Where:

- $( N )$: embedding dimension
- Similar words → similar vectors

---

### 📌 CBOW Model

Predict a center word $( w_t )$ using surrounding context:

$$
(w_{t-C}, ..., w_{t-1}, w_{t+1}, ..., w_{t+C}) \rightarrow w_t
$$

---

### 📌 Model Architecture

$$
x \rightarrow W_1 \rightarrow ReLU \rightarrow W_2 \rightarrow softmax
$$

Where:

- $( x )$: averaged one-hot context vector
- $( W_1 )$: embedding matrix
- $( W_2 )$: output weights

---

## 🔷 Dataset

- Source: Shakespeare text corpus
- Tokens: ~61,000
- Vocabulary size: ~5,700 words

---

## 🔷 Data Preprocessing Pipeline

- Text cleaning (punctuation normalization)
- Tokenization using NLTK
- Lowercasing
- Filtering non-alphabetic tokens
- Vocabulary construction

---

## 🔷 Mathematical Formulation

### Forward Propagation

$$
h = \max(0, W_1 x + b_1)
$$

$$
z = W_2 h + b_2
$$

$$
\hat{y} = softmax(z)
$$

---

### Softmax

$$
\hat{y}_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$

---

### Cost Function (Cross-Entropy)

$$
J = -\frac{1}{m} \sum [y \log(\hat{y}) + (1-y)\log(1-\hat{y})]
$$

---

### Backpropagation

$$
\delta = \hat{y} - y
$$

$$
\frac{\partial J}{\partial W_2} = \frac{1}{m} \delta h^T
$$

$$
\frac{\partial J}{\partial W_1} = \frac{1}{m} (W_2^T \delta) x^T
$$

---

## 🔷 Training Details

- Batch size: 128
- Context window: 2 words on each side
- Learning rate: 0.03 (decayed over time)
- Iterations: 150

---

## 🔷 Results

- Training cost decreases steadily
- Learned embeddings capture:
  - Semantic similarity (king ↔ queen)
  - Analogical structure (man ↔ woman)

---

## 🔷 Embedding Extraction

Final embeddings computed as:

$$
E = \frac{W_1^T + W_2}{2}
$$

---

## 🔷 Visualization

- PCA used to reduce dimensions (50 → 2)
- Words plotted in 2D space
- Clusters indicate semantic similarity

---

## 🔷 Project Structure

```text
├── shakespeare.txt
├── utils.py
├── Word_Embeddings_CBOW.ipynb
└── README.md
```

## 🔷 How to Run

### 1. Install dependencies:

```bash
pip install numpy nltk matplotlib
```

### 2. Download tokenizer:

```python
import nltk
nltk.download('punkt')
```

### 3. Run the notebook:

```bash
jupyter notebook
```

## 🔷 Dependencies

- NumPy
- NLTK
- Matplotlib

---

## 🔷 Key Learnings

- Word embeddings capture meaning through context
- Neural networks can learn linguistic structure
- Backpropagation enables efficient training
- Even simple models can produce powerful representations

---

## 🔷 Limitations

- CBOW ignores word order
- Struggles with rare words
- Limited contextual understanding

---

## 🔷 Future Improvements

- Implement Skip-gram model
- Use negative sampling
- Train on larger datasets
- Compare with pretrained embeddings (Word2Vec, GloVe)

---

## 🔷 References

- Mikolov et al. (2013) — Word2Vec
- NLP Specialization (DeepLearning.AI)

---

## 🔷 Final Insight

> “You shall know a word by the company it keeps.” — J.R. Firth

CBOW operationalizes this idea mathematically, learning meaning from context.
