# 🍔 Review Analysis of Amazon Fine Food

An end-to-end Machine Learning pipeline and highly premium interactive **Streamlit** web application designed to classify, analyze, and visualize the sentiment of Amazon Fine Food reviews.

---

## 🚀 Key Features

* **Advanced NLP Sentiment Classifier**: Utilizes a pre-trained **Logistic Regression** model coupled with a **TF-IDF Vectorizer** (1-3 ngrams) to identify positive and negative sentiments with high accuracy.
* **Streamlit Interactive Dashboard**: Beautiful custom styling with interactive components, micro-animations, and harmonized colors.
* **Role-Based Authentication (User/Admin)**:
  * **User registration & login** with password hashing (SHA-256) stored securely in a local **SQLite** database.
  * **Admin control console** to approve new user registrations, revoke access, and delete accounts in real-time.
* **Dynamic Bulk Predictions**: Upload any bulk review dataset in CSV format (requiring a `review` column), and view predictions instantly.
* **Rich Visual Analytics**: Toggle summaries to view positive/negative counts, interactive pie charts for sentiment distribution, and download detailed predictions as a new CSV.

---

## 📂 Repository Structure

The project directory has been refined into a standard, modular repository structure. All hardcoded path coordinates have been modified to resolve dynamically relative to their execution paths:

```
Reviews analysis of amazon fine food/
│
├── .gitignore                   # Excludes stateful database, caches, checkpoints, and pyc files
├── requirements.txt             # Unified project dependencies list
├── README.md                    # Modern, comprehensive guide to the project
│
├── Code/
│   ├── app.py                   # Streamlit web app (with dynamic SQLite & model pickles loading)
│   ├── amazon_food_prediction.ipynb # Jupyter notebook for model training & data exploration
│   └── users.db                 # [Ignored] Local SQLite Database (auto-created on runtime)
│
├── Dataset/                     
│   ├── Amazonfood.csv           # Model training dataset
│   └── test.csv                 # Sample test dataset for bulk upload
│
└── pickles/                     
    ├── text_model.pkl           # Pre-trained Logistic Regression classifier
    └── text_tfidf.pkl           # Trained TF-IDF Vectorizer (ngram range: 1-3)
```

---

## 🛠️ Setup & Installation

### 1. Clone the Repository
Clone this repository to your local system:
```bash
git clone <your-repository-url>
cd "Reviews analysis of amazon fine food"
```

### 2. Set Up a Virtual Environment (Recommended)
Creating an isolated environment keeps your system clean:
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
Install all required libraries using the standardized requirements file:
```bash
pip install -r requirements.txt
```

---

## 🖥️ Running the Project

### A. Run the Interactive Dashboard
To launch the Streamlit web application, run the following command from the repository root:
```bash
streamlit run Code/app.py
```
> **Note**: The application features an automated startup check. If required NLTK corpuses (`stopwords`, `wordnet`, `omw-1.4`) are not found on your system, they will be downloaded silently on startup without crashing the application!

### B. Explore the Model Pipeline
To examine or retrain the Logistic Regression model, open the Jupyter notebook in your preferred environment:
```bash
jupyter notebook Code/amazon_food_prediction.ipynb
```

---

## 🔒 Security & gitignore

A specialized `.gitignore` file has been added to exclude temporary checkpoints, compilation files, virtual environments, and stateful database files:
* **SQLite Database (`Code/users.db`)**: Kept local and never committed to Git. A clean, local SQLite database will automatically initialize itself the moment any developer starts the Streamlit app.
* **Notebook Checkpoints**: `.ipynb_checkpoints/` directories are filtered out to keep the Git timeline clean.
