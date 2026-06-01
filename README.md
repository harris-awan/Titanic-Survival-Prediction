# Titanic Survival Prediction (Machine Learning)

Building directly on the exploratory data analysis from my previous project, this repository contains the machine learning workflow used to construct a predictive model classifying passenger survival on the Titanic. 

🔗 **Live Notebook:** [View my original work on Kaggle](https://www.kaggle.com/code/harrisawan/titanic-ml-decision-tree-classifier)

## 🛠️ Methodology & Feature Engineering
To ensure genuine predictive power and avoid overfitting, the model implementation followed a structured statistical workflow:
* **Feature Selection:** Selected five core features based on prior EDA insights: `Pclass`, `Sex`, `Age`, `SibSp`, and `Fare`.
* **Data Imputation:** Handled missing data points in the `Age` column utilizing median imputation, ensuring standard statistical consistency across data splits.
* **Categorical Encoding:** Transformed the qualitative `Sex` variable into binary integers (0 for male, 1 for female) for baseline model compatibility.
* **Data Splitting:** Partitioned the dataset into an 80% training set and a 20% validation set using `train_test_split` to properly assess generalization accuracy.
* **Model Training:** Employed a **Decision Tree Classifier** via `scikit-learn`, explicitly constraining the tree depth to `max_depth=5` as a regularizing mechanism against variance inflation.

## 📊 Results & Competitive Performance
* **Validation Accuracy:** The model achieved an **80.45% accuracy rate** on the internal validation holdout set.
* **Kaggle Competition Score:** Upon submission to the official live Kaggle Titanic competition, the model achieved a verified public score of **0.77990**.
* **Global Standings:** This performance successfully placed my submission competitively among **12,869 teams** currently active in the global pool.

## 💡 Key Takeaways
This project successfully demonstrated how initial exploratory insights directly translate into feature engineering decisions for machine learning models. Restricting tree depth taught me the practical balance between model bias and variance, proving that simple, regularized models often yield highly stable predictions on unseen real-world testing distributions.
