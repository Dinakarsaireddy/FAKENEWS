import os
import re
import string
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib
matplotlib.use('Agg')  # non-interactive backend (prevents blocking)
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ---------------- User paths ----------------
BASE_PATH = r"C:\Users\dhina\OneDrive\Desktop\fakenews"
FAKE_CSV = os.path.join(BASE_PATH, "Fake.csv")
TRUE_CSV = os.path.join(BASE_PATH, "True.csv")
MANUAL_OUT = os.path.join(BASE_PATH, "manual_testing.csv")

RANDOM_STATE = 42
N_MANUAL = 10
TFIDF_MAX_FEATURES = 5000

# ---------------- Load datasets ----------------
df_fake = pd.read_csv(FAKE_CSV)
df_true = pd.read_csv(TRUE_CSV)

print("Raw shapes -> fake:", df_fake.shape, " true:", df_true.shape)

# ---------------- Label and extract manual tests ----------------
df_fake = df_fake.copy()
df_true = df_true.copy()
df_fake.loc[:, "class"] = 0
df_true.loc[:, "class"] = 1

df_fake_manual_testing = df_fake.tail(N_MANUAL).copy()
df_true_manual_testing = df_true.tail(N_MANUAL).copy()

if len(df_fake) > N_MANUAL:
    df_fake = df_fake.iloc[:-N_MANUAL].reset_index(drop=True)
if len(df_true) > N_MANUAL:
    df_true = df_true.iloc[:-N_MANUAL].reset_index(drop=True)

# Save manual tests
df_manual_testing = pd.concat([df_fake_manual_testing, df_true_manual_testing], ignore_index=True)
df_manual_testing.to_csv(MANUAL_OUT, index=False, encoding='utf-8')
print("Saved manual test samples ->", MANUAL_OUT)

# ---------------- Merge train data ----------------
df_merge = pd.concat([df_fake, df_true], ignore_index=True)
df_merge = df_merge.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

if 'text' not in df_merge.columns:
    df_merge['text'] = df_merge.get('title', '').fillna('').astype(str)

for c in ['title', 'subject', 'date']:
    if c in df_merge.columns:
        df_merge.drop(columns=c, inplace=True)

print("Merged train shape:", df_merge.shape)
print("Columns:", df_merge.columns.tolist())
print("\nNull counts:\n", df_merge.isnull().sum())

df_merge['text'] = df_merge['text'].fillna('').astype(str)
df = df_merge.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

# ---------------- Text cleaning ----------------
def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r'\[.*?\]', ' ', text)
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'<.*?>+', ' ', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), ' ', text)
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\w*\d\w*', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['clean'] = df['text'].apply(clean_text)

# ---------------- Visualization (non-blocking, saved to PNGs) ----------------
plot_dir = os.path.join(BASE_PATH, "plots")
os.makedirs(plot_dir, exist_ok=True)

# Class distribution
plt.figure(figsize=(6,4))
sns.countplot(x='class', data=df)
plt.title("Fake (0) vs Real (1) News Distribution")
plt.xlabel("News Type")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(os.path.join(plot_dir, "class_distribution.png"))
plt.close()

# Word count distribution
df['word_count'] = df['clean'].apply(lambda s: len(s.split()))
plt.figure(figsize=(8,4))
sns.histplot(data=df, x='word_count', hue='class', kde=True, element='step', stat='density')
plt.title("Word Count Distribution per Class")
plt.xlabel("Number of Words")
plt.ylabel("Density")
plt.tight_layout()
plt.savefig(os.path.join(plot_dir, "wordcount_distribution.png"))
plt.close()

print(f"✅ Saved plots to: {plot_dir}")

# ---------------- Train/test split ----------------
X = df['clean']
y = df['class']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
)

# ---------------- TF-IDF ----------------
vectorizer = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES, ngram_range=(1,2), stop_words='english')
Xv_train = vectorizer.fit_transform(X_train)
Xv_test = vectorizer.transform(X_test)

# ---------------- Logistic Regression ----------------
lr = LogisticRegression(max_iter=1000, solver='liblinear', random_state=RANDOM_STATE)
lr.fit(Xv_train, y_train)
pred_lr = lr.predict(Xv_test)
print("\n=== Logistic Regression ===")
print("Accuracy:", accuracy_score(y_test, pred_lr))
print(classification_report(y_test, pred_lr, digits=4))
plt.figure()
sns.heatmap(confusion_matrix(y_test, pred_lr), annot=True, fmt='d', cmap='Blues')
plt.title("Logistic Regression Confusion Matrix")
plt.tight_layout()
plt.savefig(os.path.join(plot_dir, "logreg_confusion.png"))
plt.close()

# ---------------- Decision Tree ----------------
dt = DecisionTreeClassifier(random_state=RANDOM_STATE, max_depth=20)
dt.fit(Xv_train, y_train)
pred_dt = dt.predict(Xv_test)
print("\n=== Decision Tree ===")
print("Accuracy:", accuracy_score(y_test, pred_dt))
print(classification_report(y_test, pred_dt, digits=4))
plt.figure()
sns.heatmap(confusion_matrix(y_test, pred_dt), annot=True, fmt='d', cmap='Greens')
plt.title("Decision Tree Confusion Matrix")
plt.tight_layout()
plt.savefig(os.path.join(plot_dir, "decisiontree_confusion.png"))
plt.close()

# ---------------- Multinomial Naive Bayes ----------------
mnb = MultinomialNB()
mnb.fit(Xv_train, y_train)
pred_mnb = mnb.predict(Xv_test)
print("\n=== MultinomialNB ===")
print("Accuracy:", accuracy_score(y_test, pred_mnb))
print(classification_report(y_test, pred_mnb, digits=4))

# ---------------- Gradient Boosting (tuned) ----------------
try:
    gbc = GradientBoostingClassifier(n_estimators=60, max_depth=3, subsample=0.8, random_state=RANDOM_STATE)
    gbc.fit(Xv_train, y_train)
    pred_gbc = gbc.predict(Xv_test)
    print("\n=== Gradient Boosting (tuned) ===")
    print("Accuracy:", accuracy_score(y_test, pred_gbc))
    print(classification_report(y_test, pred_gbc, digits=4))
except KeyboardInterrupt:
    print("\n⏹️ Gradient Boosting training interrupted. Skipping GBC.")
    gbc = None
except Exception as e:
    print(f"\n⚠️ Gradient Boosting failed: {e}")
    gbc = None

# ---------------- Random Forest ----------------
rfc = RandomForestClassifier(n_estimators=100, max_depth=12, n_jobs=-1, random_state=RANDOM_STATE)
rfc.fit(Xv_train, y_train)
pred_rfc = rfc.predict(Xv_test)
print("\n=== Random Forest ===")
print("Accuracy:", accuracy_score(y_test, pred_rfc))
print(classification_report(y_test, pred_rfc, digits=4))

# ---------------- Evaluate on manual test samples ----------------
manual = df_manual_testing.copy()
if 'text' not in manual.columns:
    manual['text'] = manual.get('title', '').fillna('').astype(str)
manual['text'] = manual['text'].fillna('').astype(str)
manual['clean'] = manual['text'].apply(clean_text)
X_manual = vectorizer.transform(manual['clean'])

manual['pred_lr'] = lr.predict(X_manual)
manual['pred_dt'] = dt.predict(X_manual)
manual['pred_mnb'] = mnb.predict(X_manual)
manual['pred_rfc'] = rfc.predict(X_manual)
if gbc is not None:
    try:
        manual['pred_gbc'] = gbc.predict(X_manual)
    except Exception:
        manual['pred_gbc'] = np.nan
else:
    manual['pred_gbc'] = np.nan

manual['actual_label'] = manual['class'].map({0:'fake', 1:'true'})
manual['pred_lr_label']  = manual['pred_lr'].map({0:'fake', 1:'true'})
manual['pred_dt_label']  = manual['pred_dt'].map({0:'fake', 1:'true'})
manual['pred_mnb_label'] = manual['pred_mnb'].map({0:'fake', 1:'true'})
manual['pred_rfc_label'] = manual['pred_rfc'].map({0:'fake', 1:'true'})
manual['pred_gbc_label'] = manual['pred_gbc'].map({0:'fake', 1:'true'}) if 'pred_gbc' in manual.columns else np.nan

pd.set_option('display.max_colwidth', 200)
print("\nManual test results (LR / DT / MNB / RFC / GBC):")
print(manual[['text','actual_label','pred_lr_label','pred_dt_label','pred_mnb_label','pred_rfc_label','pred_gbc_label']].to_string(index=False))

# ---------------- Manual Testing Function ----------------
def output_label(n):
    return "Fake News" if n == 0 else "Not A Fake News"

def manual_testing(news_text: str):
    new_df = pd.DataFrame({"text":[news_text]})
    new_df['clean'] = new_df['text'].apply(clean_text)
    new_xv = vectorizer.transform(new_df['clean'])
    p_lr = lr.predict(new_xv)[0]
    p_dt = dt.predict(new_xv)[0]
    p_mnb = mnb.predict(new_xv)[0]
    p_rfc = rfc.predict(new_xv)[0]
    p_gbc = None
    if gbc is not None:
        try:
            p_gbc = gbc.predict(new_xv)[0]
        except Exception:
            p_gbc = None

    print("\nLR Prediction:  ", output_label(p_lr))
    print("DT Prediction:  ", output_label(p_dt))
    print("MNB Prediction: ", output_label(p_mnb))
    print("RFC Prediction: ", output_label(p_rfc))
    if p_gbc is not None:
        print("GBC Prediction: ", output_label(p_gbc))
    else:
        print("GBC Prediction:  (not available)")

# ---------------- Interactive manual testing ----------------
print("\nEnter news text to classify (press Enter on empty line to skip):")
for i in range(3):
    try:
        news = input(f"News #{i+1}: ").strip()
    except EOFError:
        news = ""
    if news == "":
        print("Skipping empty input.")
    else:
        manual_testing(news)

print("\n✅ Script finished. All results & plots saved in:", BASE_PATH)
