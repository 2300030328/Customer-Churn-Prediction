# Customer Churn Prediction

## 📌 Project Overview
This project predicts customer churn using a Feedforward Neural Network.

## 📊 Dataset
Dataset used: Telco Customer Churn Dataset  
Source: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Download the dataset and place the CSV file inside the project folder before running the code.
## ⚙️ Setup Instructions

### Step 1: Create Virtual Environment (Recommended)
python -m venv venv
venv\Scripts\activate   (Windows)

### Step 2: Install Requirements
pip install -r requirements.txt

### Step 3: Train Model (First Time Only)
python train.py

### Step 4: Run Backend Server
uvicorn main:app --reload

### Step 5: Access API
Open: http://127.0.0.1:8000

### Step 6: To Stop the Server
Press Ctrl + C