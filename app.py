from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for web
import matplotlib.pyplot as plt
import plotly
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import json
import os
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from DataPreprocessing import *
from LogisticRegression import log_reg_y_pred as lr
from KNN import knn_pred as knn
from NaiveBayes import nb_predictions as nb
from SVM import svm_poly_pred as svm
from DecisionTree import gini_d_tree_y_pred as dt
from RandomForest import gini_rd_frst_y_pred as rdf
from utils.plotting import plot_confusion_matrices, plot_scores

app = Flask(__name__)

# Ensure plots directory exists
os.makedirs('static/plots', exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/compare', methods=['POST'])
def compare():
    # y_test is already available from DataPreprocessing import
    
    # Generate predictions
    predictions = {
        'Logistic Regression': lr,
        'K Nearest Neighbor': knn,
        'Naive Bayes': nb,
        'Support Vector Machine': svm,
        'Decision Tree': dt,
        'Random Forest': rdf
    }

    # Calculate metrics
    results = {}
    confusion_matrices = []
    algorithms = []
    accuracies = []
    precisions = []
    recalls = []
    f1_scores = []
    
    for name, preds in predictions.items():
        cm = confusion_matrix(y_test, preds)
        cr = classification_report(y_test, preds, output_dict=True)
        accuracy = accuracy_score(y_test, preds)
        
        # Extract metrics from classification report
        precision = cr['weighted avg']['precision']
        recall = cr['weighted avg']['recall']
        f1 = cr['weighted avg']['f1-score']
        
        results[name] = {
            'confusion_matrix': cm.tolist(),  # Convert to list for JSON serialization
            'classification_report': cr,
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1)
        }
        
        # Collect data for plotting
        confusion_matrices.append(cm)
        algorithms.append(name)
        accuracies.append(accuracy)
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

    # Create interactive Plotly charts
    charts = create_interactive_charts(algorithms, accuracies, precisions, recalls, f1_scores, confusion_matrices)
    
    # Save static matplotlib plots
    save_static_plots(algorithms, accuracies, precisions, recalls, f1_scores, confusion_matrices)

    return render_template('results.html', 
                         results=results, 
                         algorithms=algorithms,
                         charts=charts)

@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    """API endpoint to get metrics as JSON"""
    predictions = {
        'Logistic Regression': lr,
        'K Nearest Neighbor': knn,
        'Naive Bayes': nb,
        'Support Vector Machine': svm,
        'Decision Tree': dt,
        'Random Forest': rdf
    }
    
    metrics_data = []
    for name, preds in predictions.items():
        accuracy = accuracy_score(y_test, preds)
        cr = classification_report(y_test, preds, output_dict=True)
        
        metrics_data.append({
            'algorithm': name,
            'accuracy': float(accuracy),
            'precision': float(cr['weighted avg']['precision']),
            'recall': float(cr['weighted avg']['recall']),
            'f1_score': float(cr['weighted avg']['f1-score'])
        })
    
    return jsonify(metrics_data)

@app.route('/predict', methods=['POST'])
def predict_income():
    """API endpoint for individual income prediction"""
    print(f"🔍 Predict route called - Method: {request.method}")
    print(f"📝 Form data: {dict(request.form)}")
    
    try:
        # Get form data with validation
        age_str = request.form.get('age')
        education_str = request.form.get('education_num')
        hours_str = request.form.get('hours_per_week')
        sex_str = request.form.get('sex')
        
        print(f"📊 Raw form values: age={age_str}, edu={education_str}, hours={hours_str}, sex={sex_str}")
        
        if not all([age_str, education_str, hours_str, sex_str]):
            return jsonify({'error': 'Missing required fields'}), 400
        
        # Convert to integers
        age = int(age_str)
        education_num = int(education_str)
        hours_per_week = int(hours_str)
        sex = int(sex_str)
        
        print(f"✅ Parsed values: age={age}, edu={education_num}, hours={hours_per_week}, sex={sex}")
        
        # Create input array for prediction (matching the training data format)
        # Based on DataPreprocessing.py final features: age, education-num, hours-per-week, sex
        user_input = np.array([[age, education_num, hours_per_week, sex]])
        
        # Import trained models for individual prediction
        from sklearn.linear_model import LogisticRegression
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.naive_bayes import GaussianNB
        from sklearn.svm import SVC
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.ensemble import RandomForestClassifier
        
        # Get training data
        from DataPreprocessing import x_train, y_train
        
        # Train models for prediction (quick training for real-time prediction)
        models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
            'Naive Bayes': GaussianNB(),
            'SVM': SVC(kernel='rbf', random_state=42, probability=True),
            'Decision Tree': DecisionTreeClassifier(random_state=42, criterion='gini'),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, criterion='gini')
        }
        
        predictions = {}
        probabilities = {}
        
        for name, model in models.items():
            # Train the model
            model.fit(x_train, y_train)
            
            # Make prediction
            pred = model.predict(user_input)[0]
            pred_proba = model.predict_proba(user_input)[0] if hasattr(model, 'predict_proba') else [0.5, 0.5]
            
            predictions[name] = int(pred)
            probabilities[name] = {
                'low_income': float(pred_proba[0]),
                'high_income': float(pred_proba[1])
            }
        
        # Calculate ensemble prediction (majority vote)
        votes = list(predictions.values())
        ensemble_prediction = 1 if sum(votes) > len(votes) / 2 else 0
        confidence = sum(votes) / len(votes) if ensemble_prediction == 1 else 1 - sum(votes) / len(votes)
        
        # Prepare response
        income_label = ">$50K" if ensemble_prediction == 1 else "≤$50K"
        
        response_data = {
            'prediction': income_label,
            'confidence': float(confidence),
            'ensemble_prediction': int(ensemble_prediction),
            'individual_predictions': predictions,
            'probabilities': probabilities,
            'user_input': {
                'age': age,
                'education_level': education_num,
                'hours_per_week': hours_per_week,
                'gender': 'Male' if sex == 1 else 'Female'
            }
        }
        
        print(f"🎉 Prediction successful: {income_label} with {confidence:.1%} confidence")
        return jsonify(response_data)
        
    except ValueError as e:
        print(f"❌ ValueError in prediction: {str(e)}")
        return jsonify({'error': f'Invalid input data: {str(e)}'}), 400
    except Exception as e:
        print(f"❌ Unexpected error in prediction: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

def create_interactive_charts(algorithms, accuracies, precisions, recalls, f1_scores, confusion_matrices):
    """Create interactive Plotly charts"""
    charts = {}
    
    # 1. Metrics comparison bar chart
    fig_metrics = go.Figure()
    fig_metrics.add_trace(go.Bar(name='Accuracy', x=algorithms, y=accuracies, marker_color='#3498db'))
    fig_metrics.add_trace(go.Bar(name='Precision', x=algorithms, y=precisions, marker_color='#2ecc71'))
    fig_metrics.add_trace(go.Bar(name='Recall', x=algorithms, y=recalls, marker_color='#e74c3c'))
    fig_metrics.add_trace(go.Bar(name='F1 Score', x=algorithms, y=f1_scores, marker_color='#f39c12'))
    
    fig_metrics.update_layout(
        title='Model Performance Comparison',
        xaxis_title='Algorithm',
        yaxis_title='Score',
        barmode='group',
        template='plotly_white',
        height=500,
        hovermode='x unified'
    )
    charts['metrics_comparison'] = json.dumps(fig_metrics, cls=plotly.utils.PlotlyJSONEncoder)
    
    # 2. Accuracy radar chart
    fig_radar = go.Figure()
    fig_radar.add_trace(go.Scatterpolar(
        r=accuracies,
        theta=algorithms,
        fill='toself',
        name='Accuracy',
        line_color='#3498db'
    ))
    
    fig_radar.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )),
        showlegend=True,
        title='Accuracy Radar Chart',
        template='plotly_white',
        height=500
    )
    charts['radar_chart'] = json.dumps(fig_radar, cls=plotly.utils.PlotlyJSONEncoder)
    
    # 3. Confusion matrices heatmaps (first 6 models)
    fig_cm = make_subplots(
        rows=2, cols=3,
        subplot_titles=algorithms,
        specs=[[{'type': 'heatmap'}, {'type': 'heatmap'}, {'type': 'heatmap'}],
               [{'type': 'heatmap'}, {'type': 'heatmap'}, {'type': 'heatmap'}]]
    )
    
    for idx, (cm, alg) in enumerate(zip(confusion_matrices, algorithms)):
        row = idx // 3 + 1
        col = idx % 3 + 1
        
        fig_cm.add_trace(
            go.Heatmap(
                z=cm,
                x=['Predicted 0', 'Predicted 1'],
                y=['Actual 0', 'Actual 1'],
                colorscale='Blues',
                showscale=(idx == 0),
                text=cm,
                texttemplate='%{text}',
                textfont={"size": 16}
            ),
            row=row, col=col
        )
    
    fig_cm.update_layout(
        title_text='Confusion Matrices for All Models',
        height=800,
        template='plotly_white'
    )
    charts['confusion_matrices'] = json.dumps(fig_cm, cls=plotly.utils.PlotlyJSONEncoder)
    
    # 4. Line chart showing metrics across models
    fig_line = go.Figure()
    fig_line.add_trace(go.Scatter(x=algorithms, y=accuracies, mode='lines+markers', name='Accuracy', line=dict(width=3)))
    fig_line.add_trace(go.Scatter(x=algorithms, y=precisions, mode='lines+markers', name='Precision', line=dict(width=3)))
    fig_line.add_trace(go.Scatter(x=algorithms, y=recalls, mode='lines+markers', name='Recall', line=dict(width=3)))
    fig_line.add_trace(go.Scatter(x=algorithms, y=f1_scores, mode='lines+markers', name='F1 Score', line=dict(width=3)))
    
    fig_line.update_layout(
        title='Metrics Trend Across Models',
        xaxis_title='Algorithm',
        yaxis_title='Score',
        template='plotly_white',
        height=500,
        hovermode='x unified'
    )
    charts['metrics_trend'] = json.dumps(fig_line, cls=plotly.utils.PlotlyJSONEncoder)
    
    return charts

def save_static_plots(algorithms, accuracies, precisions, recalls, f1_scores, confusion_matrices):
    """Save static matplotlib plots for fallback"""
    
    # Metrics bar chart
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(algorithms))
    width = 0.2
    
    ax.bar(x - 1.5*width, accuracies, width, label='Accuracy', color='#3498db')
    ax.bar(x - 0.5*width, precisions, width, label='Precision', color='#2ecc71')
    ax.bar(x + 0.5*width, recalls, width, label='Recall', color='#e74c3c')
    ax.bar(x + 1.5*width, f1_scores, width, label='F1 Score', color='#f39c12')
    
    ax.set_xlabel('Algorithm', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(algorithms, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('static/plots/metrics_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Confusion matrices
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()
    
    for idx, (cm, alg) in enumerate(zip(confusion_matrices, algorithms)):
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx], 
                   cbar=False, square=True, linewidths=1)
        axes[idx].set_title(alg, fontsize=12, fontweight='bold')
        axes[idx].set_xlabel('Predicted')
        axes[idx].set_ylabel('Actual')
    
    plt.suptitle('Confusion Matrices for All Models', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig('static/plots/confusion_matrices.png', dpi=150, bbox_inches='tight')
    plt.close()

if __name__ == '__main__':
    app.run(debug=True)