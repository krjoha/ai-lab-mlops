#!/usr/bin/env python3
"""
Model training task with MLflow integration.
Can be run standalone or as part of Airflow DAG.
"""
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import VotingClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import MaxAbsScaler
import re
import string
import json
from datetime import datetime
import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature


def preprocess_text(text):
    """Enhanced text preprocessing for better feature extraction"""
    if pd.isna(text):
        return ""
    
    # Convert to lowercase
    text = str(text).lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Remove excessive punctuation but keep some for sentiment
    text = re.sub(r'[!]{2,}', '!', text)
    text = re.sub(r'[?]{2,}', '?', text)
    text = re.sub(r'[.]{3,}', '...', text)
    
    return text

def augment_data(df):
    """Simple data augmentation techniques"""
    augmented_rows = []
    
    for _, row in df.iterrows():
        text = row['text']
        sentiment = row['sentiment']
        
        # Original text
        augmented_rows.append({'text': text, 'sentiment': sentiment})
        
        # Synonym replacement for some variety (simple version)
        if 'amazing' in text.lower():
            aug_text = text.lower().replace('amazing', 'incredible')
            augmented_rows.append({'text': aug_text, 'sentiment': sentiment})
        elif 'terrible' in text.lower():
            aug_text = text.lower().replace('terrible', 'awful')
            augmented_rows.append({'text': aug_text, 'sentiment': sentiment})
        elif 'great' in text.lower():
            aug_text = text.lower().replace('great', 'excellent')
            augmented_rows.append({'text': aug_text, 'sentiment': sentiment})
        elif 'bad' in text.lower():
            aug_text = text.lower().replace('bad', 'poor')
            augmented_rows.append({'text': aug_text, 'sentiment': sentiment})
    
    return pd.DataFrame(augmented_rows)

def train_model():
    """Train enhanced sentiment model and register in MLflow"""
    print("Starting enhanced model training task with MLflow...")

    # Set MLflow tracking URI (local server)
    mlflow.set_tracking_uri("http://localhost:5000")

    # Set or create experiment
    experiment_name = "sentiment_classification"
    try:
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if experiment is None:
            experiment_id = mlflow.create_experiment(experiment_name)
        else:
            experiment_id = experiment.experiment_id
    except Exception as e:
        print(f"MLflow connection issue: {e}")
        print("Continuing without MLflow logging...")
        experiment_id = None

    # Create output directory for local artifacts (backup)
    model_dir = Path("./artifacts/model")
    model_dir.mkdir(parents=True, exist_ok=True)

    # Load training data from CSV file
    training_data_path = Path("./artifacts/data/training_data.csv")
    if not training_data_path.exists():
        raise FileNotFoundError(f"Training data not found at {training_data_path}. Please ensure the training data CSV file exists.")

    print(f"Loading training data from {training_data_path}")
    df = pd.read_csv(training_data_path)
    print(f"Loaded {len(df)} samples")
    
    # Preprocess text data
    print("Preprocessing text data...")
    df['text'] = df['text'].apply(preprocess_text)
    
    # Apply data augmentation
    print("Applying data augmentation...")
    df_augmented = augment_data(df)
    print(f"Training with {len(df_augmented)} samples (after augmentation)")

    # Create enhanced TF-IDF vectorizer with better parameters for CPU performance
    tfidf = TfidfVectorizer(
        max_features=3000,  # Increased features for better representation
        ngram_range=(1, 3),  # Include trigrams for better context
        lowercase=True,
        stop_words='english',
        min_df=2,  # Remove very rare terms
        max_df=0.95,  # Remove very common terms
        sublinear_tf=True,  # Use log-scaled TF
        use_idf=True,
        smooth_idf=True,
        norm='l2'
    )
    
    # Create ensemble of efficient CPU-optimized classifiers
    lr_classifier = LogisticRegression(
        random_state=42, 
        max_iter=2000,
        C=1.0,  # L2 regularization
        solver='liblinear',  # Efficient for small datasets
        class_weight='balanced'  # Handle class imbalance
    )
    
    nb_classifier = MultinomialNB(
        alpha=0.1,  # Laplace smoothing
        class_prior=None
    )
    
    svm_classifier = LinearSVC(
        random_state=42,
        C=0.1,  # Strong regularization for generalization
        class_weight='balanced',
        max_iter=2000,
        dual=False  # Faster for n_samples > n_features
    )
    
    # Ensemble classifier (hard voting since LinearSVC doesn't support predict_proba)
    ensemble_classifier = VotingClassifier(
        estimators=[
            ('lr', lr_classifier),
            ('nb', nb_classifier),
            ('svm', svm_classifier)
        ],
        voting='hard'  # Use predicted classes instead
    )
    
    # Create pipeline with scaling and ensemble
    pipeline = Pipeline([
        ('tfidf', tfidf),
        ('scaler', MaxAbsScaler()),  # Scale features for SVM
        ('classifier', ensemble_classifier)
    ])

    # Start MLflow run
    with mlflow.start_run(experiment_id=experiment_id) as run:
        # Log enhanced parameters
        mlflow.log_param("model_type", "EnsembleClassifier")
        mlflow.log_param("ensemble_components", "LogisticRegression+MultinomialNB+LinearSVC")
        mlflow.log_param("vectorizer_max_features", 3000)
        mlflow.log_param("vectorizer_ngram_range", "(1, 3)")
        mlflow.log_param("vectorizer_stop_words", "english")
        mlflow.log_param("vectorizer_min_df", 2)
        mlflow.log_param("vectorizer_max_df", 0.95)
        mlflow.log_param("training_samples", len(df_augmented))
        mlflow.log_param("original_samples", len(df))
        mlflow.log_param("data_augmentation", True)
        mlflow.log_param("preprocessing_enabled", True)
        mlflow.log_param("class_weight", "balanced")

        # Train model
        print("Training ensemble model...")
        pipeline.fit(df_augmented['text'], df_augmented['sentiment'])

        # Evaluate model with stratified cross-validation
        print("Evaluating model performance...")
        train_score = pipeline.score(df_augmented['text'], df_augmented['sentiment'])
        
        # Use stratified k-fold for better evaluation
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(
            pipeline, 
            df_augmented['text'], 
            df_augmented['sentiment'], 
            cv=skf, 
            scoring='accuracy',
            n_jobs=1  # Keep single-threaded for CPU efficiency
        )

        print(f"Training accuracy: {train_score:.3f}")
        print(f"Cross-validation score: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")
        
        # Additional evaluation metrics
        from sklearn.metrics import classification_report, confusion_matrix
        y_pred = pipeline.predict(df_augmented['text'])
        
        print("\nClassification Report:")
        print(classification_report(df_augmented['sentiment'], y_pred))

        # Log metrics
        mlflow.log_metric("training_accuracy", train_score)
        mlflow.log_metric("cv_mean_accuracy", cv_scores.mean())
        mlflow.log_metric("cv_std_accuracy", cv_scores.std())
        mlflow.log_metric("cv_min_accuracy", cv_scores.min())
        mlflow.log_metric("cv_max_accuracy", cv_scores.max())

        # Create model signature
        sample_input = df_augmented['text'].head(2)
        predictions = pipeline.predict(sample_input)
        signature = infer_signature(sample_input.tolist(), predictions)

        # Log and register model
        model_name = "sentiment_classifier"

        # Log model to MLflow (using MLflow 3.0+ approach with name parameter)
        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",  # Still needed for run context, but will show deprecation warning
            signature=signature,
        )

        # Register model in MLflow registry
        mlflow.register_model(
            model_uri=model_info.model_uri,
            name=model_name
        )

        # Get model version info
        client = mlflow.MlflowClient()
        model_versions = client.search_model_versions(f"name='{model_name}'")
        model_version = model_versions[0].version if model_versions else "1"

        print(f"Model registered in MLflow as {model_name} version {model_version}")

        # Save enhanced metadata with MLflow info
        metadata = {
            "model_type": "Ensemble (LogisticRegression + MultinomialNB + LinearSVC)",
            "training_date": datetime.now().isoformat(),
            "original_samples": len(df),
            "augmented_samples": len(df_augmented),
            "training_accuracy": float(train_score),
            "cv_accuracy": float(cv_scores.mean()),
            "cv_std": float(cv_scores.std()),
            "cv_min": float(cv_scores.min()),
            "cv_max": float(cv_scores.max()),
            "vectorizer_features": 3000,
            "ngram_range": "(1, 3)",
            "data_augmentation": True,
            "preprocessing": True,
            "ensemble_voting": "hard",
            "classes": pipeline.named_steps['classifier'].classes_.tolist(),
            "mlflow_experiment_id": str(experiment_id),
            "mlflow_run_id": run.info.run_id,
            "mlflow_model_name": model_name,
            "mlflow_model_version": model_version
        }

        # Log metadata as MLflow artifact
        metadata_path = model_dir / "model_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        mlflow.log_artifact(str(metadata_path))

        print(f"Model registered in MLflow registry: {model_name}:v{model_version}")
        print(f"MLflow run ID: {run.info.run_id}")
        print("Model training task completed successfully")

if __name__ == "__main__":
    train_model()