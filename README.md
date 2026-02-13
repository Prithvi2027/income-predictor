# Model Comparison Web Application

This project is a web application that allows users to compare different machine learning models using a Flask server. The application integrates various models, evaluates their performance, and displays the results and visualizations in a user-friendly web interface.

## Project Structure

```
model-comparison-web-app
├── app.py                     # Main entry point of the web application
├── requirements.txt           # Lists dependencies required for the project
├── README.md                  # Documentation for the project
├── Model_Comparision.ipynb    # Jupyter Notebook with model comparison code
├── DataPreprocessing.py       # Functions for loading and preprocessing the dataset
├── LogisticRegression.py       # Implementation of the Logistic Regression model
├── KNN.py                     # Implementation of the K-Nearest Neighbors model
├── NaiveBayes.py             # Implementation of the Naive Bayes model
├── SVM.py                    # Implementation of the Support Vector Machine model
├── DecisionTree.py            # Implementation of the Decision Tree model
├── RandomForest.py            # Implementation of the Random Forest model
├── templates                  # Contains HTML templates for the web application
│   ├── base.html              # Base HTML template
│   ├── index.html             # Landing page of the web application
│   └── results.html           # Displays results of the model comparisons
├── static                     # Contains static files like CSS and JavaScript
│   ├── css
│   │   └── style.css          # CSS styles for the web application
│   └── js
│       └── main.js            # JavaScript code for client-side interactivity
└── utils                      # Contains utility functions
    └── plotting.py            # Utility functions for generating plots
```

## Setup Instructions

1. **Install the required dependencies**:

   ```
   pip install -r requirements.txt
   ```

2. **Run the application**:

   ```
   python app.py
   ```

3. **Access the application**:
   Open your web browser and go to `http://127.0.0.1:5000`.

## Usage

- The landing page allows users to initiate the model comparison process.
- After running the comparison, users can view the results, including accuracy scores, precision, recall, F1 scores, and visualizations of confusion matrices.
