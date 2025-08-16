# 🌸 Iris Classification API (FastAPI + Colab Deployment)

## 📌 Problem
The goal is to classify iris flowers into one of three species:
- **Setosa**
- **Versicolor**
- **Virginica**

based on their sepal and petal measurements.  

This project demonstrates how to deploy a **Machine Learning model** as a **FastAPI web API**.

---

## ⚙️ Model
- **Dataset**: Scikit-learn built-in Iris dataset  
- **Algorithm**: RandomForestClassifier  
- **Accuracy**: ~95% on test set  
- **Features Used**:
  - Sepal length  
  - Sepal width  
  - Petal length  
  - Petal width  

The trained model is saved as `model.pkl`.

---

## 🚀 Running the API on Google Colab
### 1️⃣ Install dependencies
```bash
!pip install fastapi uvicorn scikit-learn joblib nest_asyncio pyngrok
