import streamlit as st
from pickle import load
import warnings
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import matplotlib.pyplot as plt
import pandas as pd
import sqlite3
import hashlib
from datetime import datetime
import os

# Downloading resources dynamically on startup if not present
@st.cache_resource
def download_nltk_resources():
    required_resources = [
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4")
    ]
    for check_path, download_name in required_resources:
        try:
            nltk.data.find(check_path)
        except LookupError:
            nltk.download(download_name, quiet=True)

download_nltk_resources()

warnings.filterwarnings("ignore")

# Email validation function
def is_valid_email(email):
    """Check if email follows standard email syntax"""
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return re.match(pattern, email) is not None

# Database path relative to this script's directory
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'users.db')

# Initialize SQLite database
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    
    # Create users table with email uniqueness constraint
    c.execute('''CREATE TABLE IF NOT EXISTS users
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  username TEXT UNIQUE,
                  password TEXT,
                  email TEXT UNIQUE,
                  registered_at DATETIME,
                  approved BOOLEAN DEFAULT 0)''')
    
    # Create admin user if not exists
    c.execute("SELECT * FROM users WHERE username = 'admin'")
    if not c.fetchone():
        hashed_password = hashlib.sha256('admin123'.encode()).hexdigest()
        c.execute("INSERT INTO users (username, password, email, registered_at, approved) VALUES (?, ?, ?, ?, ?)",
                  ('admin', hashed_password, 'admin@example.com', datetime.now(), 1))
    
    conn.commit()
    conn.close()

init_db()

# Load your model and vectorizer using relative paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(BASE_DIR, 'pickles', 'text_model.pkl')
tfidf_path = os.path.join(BASE_DIR, 'pickles', 'text_tfidf.pkl')

try:
    with open(model_path, 'rb') as f:
        model = load(f)
    with open(tfidf_path, 'rb') as f:
        tfidf = load(f)
except Exception as e:
    st.error(f"Error loading model files from {model_path} or {tfidf_path}: {e}")
    st.stop()

# Database functions
def register_user(username, password, email):
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        hashed_password = hashlib.sha256(password.encode()).hexdigest()
        c.execute("INSERT INTO users (username, password, email, registered_at) VALUES (?, ?, ?, ?)",
                  (username, hashed_password, email, datetime.now()))
        conn.commit()
        return True
    except sqlite3.IntegrityError as e:
        if "email" in str(e):
            return "email_exists"
        elif "username" in str(e):
            return "username_exists"
        return False
    finally:
        conn.close()

def login_user(username, password):
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        hashed_password = hashlib.sha256(password.encode()).hexdigest()
        c.execute("SELECT * FROM users WHERE username = ? AND password = ?", (username, hashed_password))
        user = c.fetchone()
        if user:
            return user[5]  # Return approved status
        return None
    finally:
        conn.close()

def get_pending_users():
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("SELECT id, username, email, registered_at FROM users WHERE approved = 0")
        return c.fetchall()
    finally:
        conn.close()

def get_all_users():
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("SELECT id, username, email, registered_at, approved FROM users")
        return c.fetchall()
    finally:
        conn.close()

def approve_user(user_id):
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("UPDATE users SET approved = 1 WHERE id = ?", (user_id,))
        conn.commit()
        return True
    finally:
        conn.close()

def toggle_user_approval(user_id, approved):
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("UPDATE users SET approved = ? WHERE id = ?", (approved, user_id))
        conn.commit()
        return True
    finally:
        conn.close()

def delete_user(user_id):
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("DELETE FROM users WHERE id = ?", (user_id,))
        conn.commit()
        return True
    finally:
        conn.close()

lemmatizer = WordNetLemmatizer()

def preprocess(text):
    try:
        # Remove "READ MORE"
        sentance = re.sub("READ MORE", "", text)
        # Remove URLs
        sentance = re.sub(r"https?://\S+|www\.\S+", "", sentance)
        # Remove html tags
        sentance = re.sub(r"<.*?>", "", sentance)
        # Remove special characters/numbers
        sentance = re.sub("[^A-Za-z]", " ", sentance)
        # Lowercase
        sentance = sentance.lower()
        # Tokenize
        tokens = sentance.split()
        # Remove stopwords (keep important ones)
        stop_words = set(stopwords.words('english'))
        important_words = {'not', 'no', 'very', 'too', 'only', 'just'}
        stop_words = stop_words - important_words
        clean_tokens = [t for t in tokens if t not in stop_words]
        # Lemmatize
        clean_tokens = [lemmatizer.lemmatize(word) for word in clean_tokens]
        return " ".join(clean_tokens)
    except Exception as e:
        st.error(f"Error during text preprocessing: {e}")
        return ""

# Custom CSS for styling
def load_css():
    st.markdown("""
        <style>
            /* Main title */
            .main-title {
                text-align: center;
                color: #FF6B6B;
                font-size: 2.5em;
                margin-bottom: 20px;
                text-shadow: 1px 1px 3px rgba(0,0,0,0.2);
            }
            
            /* Buttons */
            .stButton>button {
                background-color: #FF6B6B;
                color: white;
                border-radius: 8px;
                border: none;
                padding: 10px 24px;
                font-weight: bold;
                transition: all 0.3s;
            }
            
            .stButton>button:hover {
                background-color: #FF8E8E;
                transform: scale(1.02);
            }
            
            /* Forms */
            .stTextInput>div>div>input, .stTextInput>div>div>input:focus {
                border: 1px solid #FF6B6B;
                border-radius: 8px;
                padding: 10px;
            }
            
            /* Sidebar */
            .sidebar .sidebar-content {
                background-color: #FFF5F5;
            }
            
            /* Dataframes */
            .dataframe {
                border-radius: 8px;
                box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            }
            
            /* Cards */
            .card {
                background: white;
                padding: 20px;
                border-radius: 10px;
                box-shadow: 0 4px 8px rgba(0,0,0,0.1);
                margin-bottom: 20px;
            }
            
            /* Divider */
            .divider {
                height: 1px;
                background: linear-gradient(to right, transparent, #FF6B6B, transparent);
                margin: 20px 0;
            }
            
            /* Success message */
            .success-message {
                color: #28a745;
                background-color: #e8f5e9;
                padding: 10px;
                border-radius: 5px;
                margin: 10px 0;
            }
            
            /* Error message */
            .error-message {
                color: #dc3545;
                background-color: #f8d7da;
                padding: 10px;
                border-radius: 5px;
                margin: 10px 0;
            }
            
            /* Info message */
            .info-message {
                color: #17a2b8;
                background-color: #e3f2fd;
                padding: 10px;
                border-radius: 5px;
                margin: 10px 0;
            }
            
            /* Admin tabs */
            .stTabs [data-baseweb="tab-list"] {
                gap: 10px;
            }
            
            .stTabs [data-baseweb="tab"] {
                height: 50px;
                padding: 0 20px;
                background-color: #F8F9FA;
                border-radius: 8px 8px 0px 0px;
                border: 1px solid #DEE2E6;
            }
            
            .stTabs [aria-selected="true"] {
                background-color: #FF6B6B;
                color: white;
            }
        </style>
    """, unsafe_allow_html=True)

load_css()

# Page config
st.set_page_config(
    page_title="Review Analysis of Amazon Fine Food",
    layout="centered",
    page_icon="🍔"
)

# Authentication state
if 'authenticated' not in st.session_state:
    st.session_state.authenticated = False
if 'username' not in st.session_state:
    st.session_state.username = None
if 'is_admin' not in st.session_state:
    st.session_state.is_admin = False

# Login/Register page
if not st.session_state.authenticated:
    st.markdown("<h1 class='main-title'>Amazon Fine Food Review Analysis</h1>", unsafe_allow_html=True)
    
    tab1, tab2, tab3 = st.tabs(["Login", "Register", "Admin"])
    
    with tab1:
        st.markdown("### User Login")
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submit = st.form_submit_button("Login")
            
            if submit:
                approved = login_user(username, password)
                if approved is None:
                    st.error("Invalid username or password.")
                elif not approved:
                    st.info("Your registration is pending admin approval. Please wait.")
                else:
                    st.session_state.authenticated = True
                    st.session_state.username = username
                    st.session_state.is_admin = (username == "admin")
                    st.rerun()
    
    with tab2:
        st.markdown("### New User Registration")
        with st.form("register_form"):
            new_username = st.text_input("Choose a username")
            new_email = st.text_input("Email")
            new_password = st.text_input("Choose a password", type="password")
            confirm_password = st.text_input("Confirm password", type="password")
            submit = st.form_submit_button("Register")
            
            if submit:
                if new_password != confirm_password:
                    st.error("Passwords do not match!")
                elif not new_username or not new_password or not new_email:
                    st.error("All fields are required!")
                elif not is_valid_email(new_email):
                    st.error("Please enter a valid email address (e.g., user@example.com)")
                else:
                    result = register_user(new_username, new_password, new_email)
                    if result == True:
                        st.success("Registration successful! Please wait for admin approval.")
                    elif result == "email_exists":
                        st.error("This email is already registered. Please use a different email.")
                    elif result == "username_exists":
                        st.error("Username already exists. Please choose another.")
                    else:
                        st.error("Registration failed. Please try again.")
    
    with tab3:
        st.markdown("### Admin Login")
        with st.form("admin_form"):
            admin_username = st.text_input("Admin Username")
            admin_password = st.text_input("Admin Password", type="password")
            submit = st.form_submit_button("Login as Admin")
            
            if submit:
                if admin_username == "admin":
                    approved = login_user(admin_username, admin_password)
                    if approved:
                        st.session_state.authenticated = True
                        st.session_state.username = admin_username
                        st.session_state.is_admin = True
                        st.rerun()
                    else:
                        st.error("Invalid admin credentials.")
                else:
                    st.error("Admin access only.")

# Main app page
else:
    # Admin panel
    if st.session_state.is_admin:
        st.sidebar.title("Admin Panel")
        st.sidebar.markdown(f"Logged in as **{st.session_state.username}** (Admin)")
        
        if st.sidebar.button("Logout"):
            st.session_state.authenticated = False
            st.session_state.username = None
            st.session_state.is_admin = False
            st.rerun()
        
        admin_tab1, admin_tab2 = st.tabs(["User Management", "Pending Approvals"])
        
        with admin_tab1:
            st.markdown("### All Registered Users")
            all_users = get_all_users()
            
            if not all_users:
                st.info("No users registered yet")
            else:
                for user in all_users:
                    status = "✅ Approved" if user[4] else "❌ Pending"
                    st.markdown(f"""
                        <div class="card">
                            <p><strong>ID:</strong> {user[0]}</p>
                            <p><strong>Username:</strong> {user[1]}</p>
                            <p><strong>Email:</strong> {user[2]}</p>
                            <p><strong>Registered:</strong> {user[3]}</p>
                            <p><strong>Status:</strong> {status}</p>
                    """, unsafe_allow_html=True)
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        if user[4]:  # If approved
                            if st.button(f"Revoke {user[1]}", key=f"revoke_{user[0]}"):
                                if toggle_user_approval(user[0], 0):
                                    st.success(f"User {user[1]} access revoked!")
                                    st.rerun()
                        else:
                            if st.button(f"Approve {user[1]}", key=f"approve_{user[0]}"):
                                if toggle_user_approval(user[0], 1):
                                    st.success(f"User {user[1]} approved!")
                                    st.rerun()
                    with col2:
                        if st.button(f"Delete {user[1]}", key=f"delete_{user[0]}"):
                            if delete_user(user[0]):
                                st.success(f"User {user[1]} deleted!")
                                st.rerun()
        
        with admin_tab2:
            st.markdown("### Pending Approvals")
            pending_users = get_pending_users()
            
            if not pending_users:
                st.info("No pending approvals")
            else:
                for user in pending_users:
                    st.markdown(f"""
                        <div class="card">
                            <p><strong>Username:</strong> {user[1]}</p>
                            <p><strong>Email:</strong> {user[2]}</p>
                            <p><strong>Registered:</strong> {user[3]}</p>
                    """, unsafe_allow_html=True)
                    
                    if st.button(f"Approve {user[1]}", key=f"approve_pending_{user[0]}"):
                        if approve_user(user[0]):
                            st.success(f"User {user[1]} approved!")
                            st.rerun()
    
    # User view
    else:
        st.sidebar.title("User Panel")
        st.sidebar.markdown(f"Welcome, **{st.session_state.username}**!")
        if st.sidebar.button("Logout"):
            st.session_state.authenticated = False
            st.session_state.username = None
            st.rerun()
    
    # Main content
    st.markdown("<h1 class='main-title'>Amazon Fine Food Review Analysis</h1>", unsafe_allow_html=True)
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    
    # File Upload
    st.markdown("### 📤 Upload your CSV file (must include a column named review):")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"], key="file_uploader")
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            
            if "review" not in df.columns:
                st.error("❌ CSV must contain a column named 'review'.")
            else:
                reviews = df["review"].astype(str)
                cleaned_reviews = reviews.apply(preprocess)
                X = tfidf.transform(cleaned_reviews)
                predictions = model.predict(X)
                
                df["prediction"] = predictions
                df["sentiment"] = df["prediction"].map({0: "Negative", 1: "Positive"})
                
                st.success("✅ Predictions completed!")
                
                # --- PROPORTIONAL BUTTONS ---
                col1, col2, col3 = st.columns([1, 1, 1])  # Equal width columns
                
                with col1:
                    show_count = st.button("🔢 Reviews Count", key="count_btn")
                
                with col2:
                    show_positive = st.button("✅ Positive Reviews", key="positive_btn")
                
                with col3:
                    show_negative = st.button("❌ Negative Reviews", key="negative_btn")
                
                st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
                
                # --- Button 1: Count Table + Chart ---
                if show_count:
                    st.markdown("#### 🔍 Reviews Summary Table")
                    sentiment_counts = df["sentiment"].value_counts().rename_axis("Sentiment").reset_index(name="Count")
                    st.dataframe(sentiment_counts.style.highlight_max(axis=0, color='lightgreen'))
                    
                    # Pie chart
                    fig, ax = plt.subplots()
                    colors = ['#FF9999', '#99FF99']
                    sentiment_counts.set_index("Sentiment").plot.pie(
                        y='Count',
                        ax=ax,
                        autopct='%1.1f%%',
                        colors=colors,
                        startangle=90,
                        legend=False
                    )
                    ax.set_ylabel('')
                    ax.set_title("Sentiment Distribution")
                    st.pyplot(fig)
                
                # --- Button 2: Positive Reviews ---
                if show_positive:
                    st.markdown("#### ✅ Positive Reviews")
                    st.dataframe(df[df["sentiment"] == "Positive"][["review"]])
                
                # --- Button 3: Negative Reviews ---
                if show_negative:
                    st.markdown("#### ❌ Negative Reviews")
                    st.dataframe(df[df["sentiment"] == "Negative"][["review"]])
                
                # --- Download Predictions ---
                st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
                st.markdown("### 📥 Download Results with Predictions")
                csv = df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📄 Download CSV",
                    data=csv,
                    file_name='review_predictions.csv',
                    mime='text/csv',
                    key="download_btn"
                )
        except Exception as e:
            st.error(f"An error occurred while processing the file: {e}")

  