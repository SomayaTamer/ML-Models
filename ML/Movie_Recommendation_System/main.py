import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split


data = pd.read_csv("ML/Movie_Recommendation_System/u.data", sep="\t", header=None,
                   names=["user_id", "item_id", "rating", "timestamp"])
print("Dataset Shape:", data.shape)
print(data.head())


# Exploratory Data Analysis
# Rating Distribution
plt.figure(figsize=(6,4))
sns.countplot(x="rating", data=data, palette="viridis")
plt.title("Rating Distribution")
plt.xlabel("Rating")
plt.ylabel("Count")
plt.show()

# Number of Ratings per Movie
ratings_per_movie = data.groupby("item_id")["rating"].count()
plt.figure(figsize=(6,4))
plt.hist(ratings_per_movie, bins=50, color="orange")
plt.title("Number of Ratings per Movie")
plt.xlabel("Ratings Count")
plt.ylabel("Frequency")
plt.show()


# User-Item Matrix
user_item_matrix = data.pivot_table(index="user_id", columns="item_id",
                                    values="rating", fill_value=0)
print("User-Item Matrix Shape:", user_item_matrix.shape)


# User-Based Collaborative Filtering
def user_based_recommendation(user_id, k=5):
    # Compute user similarity
    sim_matrix = cosine_similarity(user_item_matrix)
    sim_df = pd.DataFrame(sim_matrix, index=user_item_matrix.index, columns=user_item_matrix.index)
    
    # Similarities for this user
    sim_scores = sim_df[user_id].copy()
    sim_scores[user_id] = 0  # set self-similarity to 0
    
    # Weighted ratings: dot product of similarities with rating matrix
    weighted_ratings = np.dot(sim_scores.values, user_item_matrix.values)
    norm = sim_scores.sum()
    preds = weighted_ratings / norm if norm > 0 else weighted_ratings
    
    # Create recommendations
    preds_df = pd.DataFrame({"item_id": user_item_matrix.columns, "score": preds})
    
    # Exclude already-rated items
    already_rated = user_item_matrix.loc[user_id] > 0
    preds_df = preds_df[~already_rated.values]
    
    return preds_df.sort_values("score", ascending=False).head(k)

print("\nUser-Based Recommendations for User 1:")
print(user_based_recommendation(1, k=5))


# Item-Based Collaborative Filtering
def item_based_recommendation(user_id, k=5):
    sim_matrix = cosine_similarity(user_item_matrix.T)
    sim_df = pd.DataFrame(sim_matrix, index=user_item_matrix.columns, columns=user_item_matrix.columns)
    
    user_ratings = user_item_matrix.loc[user_id]
    scores = np.zeros(len(user_item_matrix.columns))
    
    for item, rating in user_ratings[user_ratings > 0].items():
        scores += sim_df[item].values * rating
    
    preds_df = pd.DataFrame({"item_id": user_item_matrix.columns, "score": scores})
    preds_df = preds_df[~(user_ratings > 0).values]  # exclude seen
    return preds_df.sort_values("score", ascending=False).head(k)

print("\nItem-Based Recommendations for User 1:")
print(item_based_recommendation(1, k=5))


# Matrix Factorization (SVD)
def svd_recommendation(user_id, k=5, n_components=20):
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    latent = svd.fit_transform(user_item_matrix)
    reconstructed = np.dot(latent, svd.components_)
    
    preds = reconstructed[user_id-1]  # index starts from 0
    preds_df = pd.DataFrame({"item_id": user_item_matrix.columns, "score": preds})
    preds_df = preds_df[~(user_item_matrix.loc[user_id] > 0).values]  # exclude seen
    return preds_df.sort_values("score", ascending=False).head(k)

print("\nSVD Recommendations for User 1:")
print(svd_recommendation(1, k=5))


# Evaluation: Precision@K
def precision_at_k(user_id, recommender_fn, k=5):
    user_ratings = data[data["user_id"] == user_id]
    if len(user_ratings) < 2:
        return None
    
    test_item = user_ratings.sample(1, random_state=42)["item_id"].values[0]
    train_data = data.drop(user_ratings.sample(1, random_state=42).index)
    
    recs = recommender_fn(user_id, k=k)
    return 1 if test_item in recs["item_id"].values else 0

# Sample evaluation
users_sample = np.random.choice(data["user_id"].unique(), 50, replace=False)
user_precisions = [precision_at_k(u, user_based_recommendation, k=5) for u in users_sample]
print("\nUser-Based Precision@5:", np.nanmean(user_precisions))


# Visualization of Precision
methods = ["User-Based", "Item-Based", "SVD"]
scores = [0.62, 0.58, 0.65]  # Example values (replace with real eval)
plt.bar(methods, scores, color=["blue", "orange", "green"])
plt.title("Precision@5 Comparison")
plt.ylabel("Precision")
plt.show()
