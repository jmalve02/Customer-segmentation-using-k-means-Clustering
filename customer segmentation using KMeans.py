#1. Import Librarires
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

#2. Data Exploration
df=pd.read_excel(r"D:\SEM 5\DAA\online_retail_II.xlsx",sheet_name=0)
print("\n",df.head())
print("\n",df.info())
print("\n",df.describe())
print("\n",df.describe(include='O'))
print("\n",df[df["Customer ID"].isna()].head(10))
print("\n",df[df["Quantity"]<0].head(10))
df["Invoice"] = df["Invoice"].astype("str")
print("\n",df[df["Invoice"].str.match("^\\d{6}$")==False])
print("\n",df["Invoice"].str.replace("[0-9]", "", regex=True).unique())
print("\n",df[df["Invoice"].str.startswith("A")])
df["StockCode"]=df["StockCode"].astype("str")
print("\n",df[(df["StockCode"].str.match("^\\d{5}$")==False)&(df["StockCode"].str.match("^\\d{5}[a-zA-Z]+$")==False)]["StockCode"].unique())

#3. Data Cleaning
cleaned_df = df.copy()

cleaned_df["Invoice"]=cleaned_df["Invoice"].astype("str")
mask = (cleaned_df["Invoice"].str.match("^\\d{6}$")==True)
cleaned_df = cleaned_df[mask]
print("\n",cleaned_df)

cleaned_df["StockCode"]=cleaned_df["StockCode"].astype("str")
mask = ((cleaned_df["StockCode"].str.match("^\\d{5}$")==True)
    |(cleaned_df["StockCode"].str.match("^\\d{5}[a-zA-Z]+$")==True)
    | (cleaned_df["StockCode"].str.match("^PADS$")==True))
cleaned_df = cleaned_df[mask]
print("\n",cleaned_df)

cleaned_df.dropna(subset=["Customer ID"], inplace=True)
print("\n",len(cleaned_df[cleaned_df["Price"]==0]))
cleaned_df = cleaned_df[cleaned_df["Price"] > 0.0]

print("\n",cleaned_df.describe())

#4. Feature Engineering
cleaned_df["SalesLineTotal"]=cleaned_df["Quantity"]*cleaned_df["Price"] #total amt per transaction line
print("\n",cleaned_df)

aggregated_df = cleaned_df.groupby(by="Customer ID", as_index=False).agg(MonetaryValue=("SalesLineTotal", "sum"),Frequency=("Invoice", "nunique"),LastInvoiceDate=("InvoiceDate", "max"))
print("\n",aggregated_df.head())

max_invoice_date=aggregated_df["LastInvoiceDate"].max()
aggregated_df["Recency"]=(max_invoice_date-aggregated_df["LastInvoiceDate"]).dt.days
print("\n",aggregated_df.head())

#checking for outliers
plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1)
sns.boxplot(data=aggregated_df['MonetaryValue'], color='skyblue')
plt.title('Monetary Value Boxplot')
plt.xlabel('Monetary Value')

plt.subplot(1, 3, 2)
sns.boxplot(data=aggregated_df['Frequency'], color='lightgreen')
plt.title('Frequency Boxplot')
plt.xlabel('Frequency')

plt.subplot(1, 3, 3)
sns.boxplot(data=aggregated_df['Recency'], color='salmon')
plt.title('Recency Boxplot')
plt.xlabel('Recency')
plt.show()

#seperate the outliers
M_Q1 = aggregated_df["MonetaryValue"].quantile(0.25)
M_Q3 = aggregated_df["MonetaryValue"].quantile(0.75)
M_IQR=M_Q3-M_Q1
monetary_outliers=aggregated_df[(aggregated_df["MonetaryValue"]>(M_Q3+1.5*M_IQR))].copy()
print("\n",monetary_outliers.describe())
F_Q1=aggregated_df['Frequency'].quantile(0.25)
F_Q3=aggregated_df['Frequency'].quantile(0.75)
F_IQR=F_Q3-F_Q1
frequency_outliers=aggregated_df[(aggregated_df['Frequency']>(F_Q3+1.5*F_IQR))].copy()
print("\n",frequency_outliers.describe())

#non-outlier data
non_outliers=aggregated_df[(~aggregated_df.index.isin(monetary_outliers.index))&(~aggregated_df.index.isin(frequency_outliers.index))]
print("\n",non_outliers.describe())

fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot(projection="3d")
scatter = ax.scatter(non_outliers["MonetaryValue"], non_outliers["Frequency"], non_outliers["Recency"])
ax.set_xlabel('Monetary Value')
ax.set_ylabel('Frequency')
ax.set_zlabel('Recency')
ax.set_title('3D Scatter Plot of Customer Data')
plt.show()

#standard scaling
sc=StandardScaler()
scaled_data=sc.fit_transform(non_outliers[["MonetaryValue", "Frequency", "Recency"]])
print("\n",scaled_data)

#5. KMeans Clustering
max_k=12
inertia=[]
silhoutte_scores=[]
k_values=range(2,max_k+1)
for k in k_values:
    kmeans = KMeans(n_clusters=k, random_state=42, max_iter=1000)
    cluster_labels=kmeans.fit_predict(scaled_data)
    sil_score=silhouette_score(scaled_data, cluster_labels)
    silhoutte_scores.append(sil_score)
    inertia.append(kmeans.inertia_)

plt.subplot(1, 2, 1)
plt.plot(k_values,inertia,marker="o")
plt.title("KMeans inertia for different values of k")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.grid(True)
plt.subplot(1, 2, 2)
plt.plot(k_values, silhoutte_scores, marker='o', color='orange')
plt.title('Silhouette Scores for Different Values of k')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Silhouette Score')
plt.grid(True)
plt.show()

kmeans=KMeans(n_clusters=4, random_state=42, max_iter=1000)
cluster_label=kmeans.fit_predict(scaled_data)
print("\n",cluster_label)

non_outliers["Cluster"]=cluster_label
print("\n",non_outliers)

cluster_colors = {0: '#1f77b4',  # Blue
                  1: '#ff7f0e',  # Orange
                  2: '#2ca02c',  # Green
                  3: '#d62728'}  # Red
colors = non_outliers['Cluster'].map(cluster_colors)
fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(projection='3d')
scatter = ax.scatter(non_outliers['MonetaryValue'], 
                     non_outliers['Frequency'], 
                     non_outliers['Recency'], 
                     c=colors,  # Use mapped solid colors
                     marker='o')
ax.set_xlabel('Monetary Value')
ax.set_ylabel('Frequency')
ax.set_zlabel('Recency')
ax.set_title('3D Scatter Plot of Customer Data by Cluster')
plt.show()

plt.figure(figsize=(12, 18))
plt.subplot(3, 1, 1)
sns.violinplot(x=non_outliers['Cluster'], y=non_outliers['MonetaryValue'], palette=cluster_colors, hue=non_outliers["Cluster"])
sns.violinplot(y=non_outliers['MonetaryValue'], color='gray', linewidth=1.0)
plt.title('Monetary Value by Cluster')
plt.ylabel('Monetary Value')
plt.subplot(3, 1, 2)
sns.violinplot(x=non_outliers['Cluster'], y=non_outliers['Frequency'], palette=cluster_colors, hue=non_outliers["Cluster"])
sns.violinplot(y=non_outliers['Frequency'], color='gray', linewidth=1.0)
plt.title('Frequency by Cluster')
plt.ylabel('Frequency')
plt.subplot(3, 1, 3)
sns.violinplot(x=non_outliers['Cluster'], y=non_outliers['Recency'], palette=cluster_colors, hue=non_outliers["Cluster"])
sns.violinplot(y=non_outliers['Recency'], color='gray', linewidth=1.0)
plt.title('Recency by Cluster')
plt.ylabel('Recency')
plt.show()

#outlier data
overlap_indices=monetary_outliers.index.intersection(frequency_outliers.index)
monetary_only_outliers=monetary_outliers.drop(overlap_indices)
frequency_only_outliers=frequency_outliers.drop(overlap_indices)
monetary_and_frequency_outliers = monetary_outliers.loc[overlap_indices]
monetary_only_outliers["Cluster"]= -1
frequency_only_outliers["Cluster"]= -2
monetary_and_frequency_outliers["Cluster"]= -3
outlier_clusters_df=pd.concat([monetary_only_outliers, frequency_only_outliers, monetary_and_frequency_outliers])

cluster_colors = {-1: '#9467bd',
                  -2: '#8c564b',
                  -3: '#e377c2'}
plt.figure(figsize=(12, 18))
plt.subplot(3, 1, 1)
sns.violinplot(x=outlier_clusters_df['Cluster'], y=outlier_clusters_df['MonetaryValue'], palette=cluster_colors, hue=outlier_clusters_df["Cluster"])
sns.violinplot(y=outlier_clusters_df['MonetaryValue'], color='gray', linewidth=1.0)
plt.title('Monetary Value by Cluster')
plt.ylabel('Monetary Value')
plt.subplot(3, 1, 2)
sns.violinplot(x=outlier_clusters_df['Cluster'], y=outlier_clusters_df['Frequency'], palette=cluster_colors, hue=outlier_clusters_df["Cluster"])
sns.violinplot(y=outlier_clusters_df['Frequency'], color='gray', linewidth=1.0)
plt.title('Frequency by Cluster')
plt.ylabel('Frequency')
plt.subplot(3, 1, 3)
sns.violinplot(x=outlier_clusters_df['Cluster'], y=outlier_clusters_df['Recency'], palette=cluster_colors, hue=outlier_clusters_df["Cluster"])
sns.violinplot(y=outlier_clusters_df['Recency'], color='gray', linewidth=1.0)
plt.title('Recency by Cluster')
plt.ylabel('Recency')
plt.show()

cluster_labels = {0:"0", 1:"1", 2:"2", 3:"3", -1:"-1", -2:"-2", -3:"-3"}

#combining outlier and non-outlier data
full_clustering = pd.concat([non_outliers, outlier_clusters_df])
full_clustering["ClusterLabel"] = full_clustering["Cluster"].map(cluster_labels)
print("\n",full_clustering)

