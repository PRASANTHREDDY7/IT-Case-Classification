# 🎫 IT Ticket Classifier

Automatically sorts IT support tickets into the right category (Hardware, Access, HR Support...) so they reach the right team faster.

I worked in IT support, where tickets are often sent to the wrong team first. This project compares **8 machine learning and deep learning models** on **47,837 real IT tickets** and deploys the best one as a Streamlit app.

---

## 📊 Data

- **47,837 tickets** (`all_tickets_processed_improved_v3.csv`): ticket text (`Document`) and category (`Topic_group`)
- No missing values, no duplicates
- **8 categories, imbalanced:**

| Category | Tickets |
|---|---|
| Hardware | 13,617 |
| HR Support | 10,915 |
| Access | 7,125 |
| Miscellaneous | 7,060 |
| Storage | 2,777 |
| Purchase | 2,464 |
| Internal Project | 2,119 |
| Administrative rights | 1,760 |

Ticket length ranges from 2 to 981 words (median 26).

---

## 🧪 Approach

1. **Split:** 80% train / 10% validation / 10% test, **stratified** to keep the category balance
2. **Classic ML:** TF-IDF (unigrams + bigrams, 5,000 features) → Logistic Regression, Decision Tree, Random Forest, XGBoost
3. **Deep learning:** text vectorization (20,000 tokens, 150 per ticket) + embeddings → SimpleRNN, LSTM, GRU, BiLSTM
4. **Imbalance:** `class_weight='balanced'` so small categories are not ignored
5. **Overfitting control:** dropout + early stopping on validation loss
6. **Tuning:** grid search for BiLSTM (units, embedding size, dropout), 8 combinations
7. **Metric:** **macro F1** (every category counts equally), not only accuracy

---

## 🏆 Results (test set, 4,784 tickets)

| Model | Accuracy | Macro F1 |
|---|---|---|
| **Logistic Regression (TF-IDF)** | **0.851** | **0.852** |
| XGBoost | 0.837 | 0.852 |
| BiLSTM | 0.843 | 0.845 |
| Random Forest | 0.842 | 0.845 |
| LSTM | 0.821 | 0.822 |
| GRU | 0.820 | 0.819 |
| Decision Tree | 0.767 | 0.769 |
| SimpleRNN | 0.753 | 0.736 |

Tuned BiLSTM (64 units, 64-dim embeddings, dropout 0.5): 0.844 accuracy, so tuning did not beat the simple model.

### Key finding

**The simplest model won.** Ticket categories depend mostly on keywords ("password", "laptop", "access"), which TF-IDF captures well. Deep learning added training time and complexity without better results. Logistic Regression was chosen for deployment because it is the most accurate, fastest and easiest to explain.

Other observations:

- The first SimpleRNN **overfit** (train accuracy far above validation). Dropout and early stopping reduced it.
- **Administrative rights** (the smallest category) is the hardest to classify, because it overlaps with Access tickets.

---

## 🖥️ App

`app.py` (Streamlit): type a ticket and get

- the predicted category with a **confidence score**
- a warning when confidence is below 60% (the ticket may fit more than one category)
- a bar chart of probabilities for every category
- an error message when none of the words are known to the model

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## 📁 Files

```
├── model.ipynb                            # EDA, 8 models, tuning, comparison
├── app.py                                 # Streamlit app
├── model.pkl                              # Trained Logistic Regression
├── tfidf.pkl                              # Fitted TF-IDF vectorizer
├── all_tickets_processed_improved_v3.csv  # Dataset
└── requirements.txt
```

## 🧰 Tech stack

Python · pandas · scikit-learn · XGBoost · TensorFlow/Keras · Streamlit · matplotlib

## 🔜 Next steps

- Try a transformer model (e.g. DistilBERT) to see whether it beats TF-IDF on the hard categories
- Use the model inside an AI help-desk agent that routes tickets automatically
