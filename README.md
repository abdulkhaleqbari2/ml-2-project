# Wine Quality Project
A binary classification machine learning project that predicts whether a red wine is of Good or Bad quality based on its physicochemical properties — built using Random Forest Classifier and Support Vector Machine (SVM), with in-depth EDA and correlation analysis.


📌 Problem Statement
Wine quality assessment is traditionally done by human experts through sensory evaluation — an expensive and subjective process. This project applies machine learning to automate quality prediction using measurable chemical attributes of red wine, enabling faster, cost-effective, and objective quality classification.

📊 Dataset
Dataset: Red Wine Quality – UCI Machine Learning Repository
File: winequality-red.csv
Records: 1,599 samples | Features: 11 physicochemical inputs + 1 target
FeatureDescriptionfixed acidityTartaric acid contentvolatile acidityAcetic acid — high levels lead to unpleasant tastecitric acidAdds freshness and flavorresidual sugarSugar remaining after fermentationchloridesSalt contentfree sulfur dioxideSO₂ in free form — prevents microbial growthtotal sulfur dioxideTotal SO₂ contentdensityDensity of wine relative to waterpHAcidity/basicity levelsulphatesContributes to SO₂ levelsalcoholAlcohol percentagequality⭐ Original score (0–10) → Binarized to Good (1) / Bad (0)

🎯 Target Engineering
The original quality column (scored 0–10) was transformed into a binary classification target:
pythony = df['quality'].apply(lambda y_value: 1 if y_value >= 7 else 0)

Good Quality (1): Score ≥ 7
Bad Quality (0): Score < 7


🔧 Tech Stack

Language: Python 3
Libraries: Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn
Models: Random Forest Classifier, Support Vector Machine (SVM)
Environment: Jupyter Notebook


🚀 Project Workflow
1. Data Loading & Exploration

Loaded the Red Wine Quality dataset using Pandas
Inspected shape, data types, and descriptive statistics
Confirmed no missing values in the dataset

2. Exploratory Data Analysis (EDA)

Quality Distribution: Count plot revealed a class imbalance — most wines scored between 5 and 6
Feature vs Quality:

volatile acidity decreases as wine quality increases (higher acidity → worse taste)
citric acid increases with wine quality (adds freshness and complexity)


Correlation Heatmap: Generated a full feature correlation matrix to understand inter-feature relationships and identify predictive signals

3. Feature Engineering & Preprocessing

Selected all 11 physicochemical properties as input features
Binarized the quality label into Good / Bad classes
Train-Test Split: 80% training / 20% testing (random_state=2)

4. Model Training & Evaluation
🌲 Random Forest Classifier

Ensemble model leveraging multiple decision trees for robust predictions
Evaluated using accuracy score and a full classification report (precision, recall, F1-score)

🔷 Support Vector Machine (SVM)

Kernel-based classifier effective for high-dimensional feature spaces
Evaluated using the same metrics for direct comparison


Random Forest outperformed SVM in this task, making it the final selected model for predictions.

5. Prediction on New Data

Demonstrated real-world inference by classifying custom wine samples:

Input chemical measurements → Model predicts "Good Quality Wine" or "Bad Quality Wine"




📂 Project Structure
wine-quality-prediction/
│
├── Project2.ipynb           # Main Jupyter Notebook
├── winequality-red.csv      # Dataset
└── README.md                # Project documentation


💡 Key Learnings

Tackled a binary classification problem with real-world chemical data
Applied target binarization to convert a multi-class regression target into a meaningful classification task
Performed EDA with domain insight — understanding how acidity and citric acid relate to wine quality
Compared Random Forest vs SVM and selected the best-performing model
Built a prediction pipeline for classifying new, unseen wine samples


🔮 Future Improvements

 Handle class imbalance using SMOTE or class weighting
 Tune model hyperparameters using GridSearchCV / RandomizedSearchCV
 Extend to white wine quality prediction and compare datasets
 Deploy as a web application using Streamlit or Flask
 Explore feature importance from Random Forest to identify key quality drivers
