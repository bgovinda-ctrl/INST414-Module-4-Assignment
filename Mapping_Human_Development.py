import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import seaborn as sns


# Load the HDI dataset
url = 'https://hdr.undp.org/sites/default/files/data/2020/2020_statistical_annex_all.xlsx'
df = pd.read_excel(url, sheet_name='Table 1', skiprows=4)

# Drop unnamed columns
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

# Assign country names
df['Country'] = df.iloc[:, 0]

# Keep relevant columns
df = df[['Country', 
         'Human Development Index (HDI) ',
         'Life expectancy at birth',
         'Expected years of schooling',
         'Mean years of schooling',
         'Gross national income (GNI) per capita']]

# Rename columns
df.columns = ['Country', 'HDI', 'Life_expectancy', 'Expected_years_schooling',
              'Mean_years_schooling', 'GNI_per_capita']


# Clean numeric columns
numeric_cols = ['HDI', 'Life_expectancy', 'Expected_years_schooling',
                'Mean_years_schooling', 'GNI_per_capita']

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df = df.dropna(subset=numeric_cols)


# Scale numeric data for clustering
scaler = StandardScaler()
data_scaled = scaler.fit_transform(df[numeric_cols])


# Determine optimal number of clusters
inertia = []
K = range(1, 10)
for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(data_scaled)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(8,5))
plt.plot(K, inertia, 'bo-')
plt.xlabel('Number of clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method for Optimal k')
plt.show()


# Fit KMeans with chosen k
k_optimal = 3  # choose based on Elbow plot
kmeans = KMeans(n_clusters=k_optimal, random_state=42)
df['Cluster'] = kmeans.fit_predict(data_scaled)


# Scatter plot: Life Expectancy vs Expected Years of Schooling
plt.figure(figsize=(12,7))
sns.scatterplot(
    x='Life_expectancy',
    y='Expected_years_schooling',
    size='GNI_per_capita',
    hue='Cluster',
    palette='Set2',
    data=df,
    sizes=(50, 500),
    alpha=0.7,
    edgecolor='k'
)
plt.title('HDI Clusters: Life Expectancy vs Expected Years of Schooling')
plt.xlabel('Life Expectancy (years)')
plt.ylabel('Expected Years of Schooling')
plt.xlim(0, 100)
plt.ylim(0, 32)
plt.legend(bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)
plt.tight_layout()
plt.show()


# Heatmap of cluster averages
cluster_avg = df.groupby('Cluster')[numeric_cols].mean()
plt.figure(figsize=(8,5))
sns.heatmap(cluster_avg, annot=True, fmt=".2f", cmap="YlGnBu")
plt.title('Average Values per Cluster')
plt.show()

# Radar Chart for selected countries in each cluster
def radar_chart(df_cluster, title):
    categories = list(df_cluster.columns[1:])
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    plt.figure(figsize=(8,8))
    for i, row in df_cluster.iterrows():
        values = row.drop('Country').values.flatten().tolist()
        values += values[:1]
        plt.polar(angles, values, linewidth=1, linestyle='solid', label=row['Country'])
        plt.fill(angles, values, alpha=0.1)
    
    plt.xticks(angles[:-1], categories, color='grey', size=12)
    plt.title(title, size=14, y=1.1)
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    plt.show()

# Select top 3 countries from each cluster for clarity
for c in range(k_optimal):
    df_cluster = df[df['Cluster']==c].head(3)[['Country'] + numeric_cols]
    radar_chart(df_cluster, title=f'Cluster {c} Radar Chart')


# Pairplot
sns.pairplot(df[numeric_cols + ['Cluster']], hue='Cluster', palette='Set2', diag_kind='kde', height=2.5)
plt.suptitle('Pairplot of HDI Clusters', y=1.02)
plt.show()