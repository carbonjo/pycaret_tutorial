"""
PyCaret Classification Example: Iris Dataset
Predicts iris species based on flower measurements
"""

import pandas as pd
from pycaret.classification import *

def main():
    print("=" * 60)
    print("Iris Classification with PyCaret")
    print("=" * 60)
    
    # Load data
    print("\n1. Loading Iris dataset...")
    data = pd.read_csv('data/iris_data.csv')
    print(f"   Dataset shape: {data.shape}")
    print(f"   Features: {list(data.columns[:-1])}")
    print(f"   Target: {data.columns[-1]}")
    print(f"   Classes: {data['species'].unique()}")
    
    # Initialize PyCaret
    print("\n2. Setting up PyCaret classification environment...")
    clf = setup(
        data=data,
        target='species',
        train_size=0.8,
        session_id=42,
        silent=True,
        verbose=False
    )
    
    # Compare models
    print("\n3. Comparing classification models...")
    best_models = compare_models(
        include=['lr', 'knn', 'nb', 'dt', 'rf', 'gbc', 'svm', 'mlp'],
        sort='Accuracy',
        n_select=3,
        verbose=False
    )
    
    # Create and tune best model
    print("\n4. Creating and tuning the best model...")
    if isinstance(best_models, list):
        best_model = best_models[0]
    else:
        best_model = best_models
    
    tuned_model = tune_model(best_model, verbose=False)
    
    # Evaluate model
    print("\n5. Evaluating model performance...")
    evaluate_model(tuned_model)
    
    # Finalize model
    print("\n6. Finalizing model...")
    final_model = finalize_model(tuned_model)
    
    # Save model
    print("\n7. Saving model...")
    save_model(final_model, 'models/iris_classifier')
    print("   Model saved to models/iris_classifier.pkl")
    
    # Make predictions on sample data
    print("\n8. Making sample predictions...")
    predictions = predict_model(final_model, data.tail(10))
    print("\n   Sample predictions:")
    print(predictions[['species', 'prediction_label']].to_string())
    
    print("\n" + "=" * 60)
    print("Classification complete!")
    print("=" * 60)

if __name__ == "__main__":
    import os
    os.makedirs('models', exist_ok=True)
    main()

