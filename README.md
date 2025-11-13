# 🧩 Customer Segmentation using K-Means Clustering

## 📋 Overview
This project demonstrates **Customer Segmentation** using the **K-Means Clustering** algorithm.  
It aims to group customers based on their purchasing behavior using RFM (Recency, Frequency, Monetary) analysis.  
By identifying customer segments, businesses can design personalized marketing strategies and improve engagement.

---

## 🧠 Objective
- Understand and analyze customer purchasing patterns.
- Identify key customer segments using unsupervised learning.
- Use RFM analysis to derive customer value features.
- Visualize and interpret clusters for actionable business insights.

---

## 📂 Dataset
- **Dataset Name:** Online Retail II  
- **File Used:** `online_retail_II.xlsx`  
- **Source:** UCI Machine Learning Repository  
- **Key Columns:**
  - `Invoice`
  - `StockCode`
  - `Quantity`
  - `Price`
  - `InvoiceDate`
  - `Customer ID`
# 🧩 Customer Segmentation using K-Means Clustering

## ⚙️ Workflow
1. **Data Exploration** – Loaded dataset, checked missing values & anomalies.  
2. **Data Cleaning** – Removed invalid invoices, zero-price records, and null Customer IDs.  
3. **Feature Engineering** – Calculated:
   - **Monetary Value:** Total amount spent  
   - **Frequency:** Number of transactions  
   - **Recency:** Days since last purchase  
4. **Outlier Detection** – Identified and separated outliers using IQR and boxplots.  
5. **Scaling** – Standardized RFM features using `StandardScaler`.  
6. **Clustering** – Applied **K-Means**, optimized `k` via **Elbow** & **Silhouette Score**.  
7. **Visualization** – Used **3D scatter** and **violin plots** for cluster comparison.  

---

## 🧠 Tech Stack
**Language:** Python  
**Libraries:** pandas, matplotlib, seaborn, scikit-learn  

---

## 🧩 Results
- Optimal clusters: **4**
- Clear separation of customer groups by spending and frequency.
- Outliers analyzed separately for better accuracy.

---

## 🚀 Run the Project
```bash
git clone https://github.com/your-username/customer-segmentation-kmeans.git
cd customer-segmentation-kmeans
pip install -r requirements.txt
python "customer segmentation using KMeans.py"

Requirements:-
pandas
matplotlib
seaborn
scikit-learn

Future Scope
Add dashboard for real-time insights
Compare with DBSCAN or Hierarchical Clustering
Automate RFM generation for any dataset
