import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Synthetic data for products
products = {
    'product_id': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'name': ['Laptop', 'Mouse', 'Keyboard', 'Monitor', 'Webcam', 'Headphones', 'Speaker', 'Tablet', 'Printer', 'Scanner'],
    'category': ['Electronics', 'Electronics', 'Electronics', 'Electronics', 'Electronics', 'Electronics', 'Electronics', 'Electronics', 'Electronics', 'Electronics'],
    'price': [1200, 25, 75, 300, 50, 100, 60, 250, 150, 120]
}
products_df = pd.DataFrame(products)

# Synthetic data for user browsing history
browsing_history = {
    'user_id': [1, 1, 2, 2, 3, 3, 1, 2, 3, 1],
    'product_id': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'timestamp': pd.to_datetime(['2024-01-01', '2024-01-02', '2024-01-03', '2024-01-04', '2024-01-05', '2024-01-06', '2024-01-07', '2024-01-08', '2024-01-09', '2024-01-10'])
}
browsing_history_df = pd.DataFrame(browsing_history)

# Synthetic data for purchase history
purchase_history = {
    'user_id': [1, 2, 3, 1, 2],
    'product_id': [1, 4, 6, 2, 8],
    'timestamp': pd.to_datetime(['2024-01-11', '2024-01-12', '2024-01-13', '2024-01-14', '2024-01-15'])
}
purchase_history_df = pd.DataFrame(purchase_history)

# Feature engineering: Product features based on category and price
def create_product_features(products_df):
    product_features = products_df.copy()
    product_features['is_expensive'] = product_features['price'] > products_df['price'].median()
    product_features = pd.get_dummies(product_features, columns=['category'], drop_first=True)
    product_features = product_features.drop(['name', 'price'], axis=1)
    product_features = product_features.set_index('product_id')
    return product_features

product_features_df = create_product_features(products_df)

# Collaborative filtering based on browsing history
def collaborative_filtering(user_id, browsing_history_df, product_features_df, top_n=3):
    user_browsing = browsing_history_df[browsing_history_df['user_id'] == user_id]['product_id'].unique()
    if len(user_browsing) == 0:
        return products_df.sample(top_n)['product_id'].tolist()

    user_profile = product_features_df.loc[user_browsing].mean()
    similarities = cosine_similarity(user_profile.values.reshape(1, -1), product_features_df)[0]
    similarities_df = pd.DataFrame({'product_id': product_features_df.index, 'similarity': similarities})
    recommendations = similarities_df.sort_values(by='similarity', ascending=False)
    recommendations = recommendations[~recommendations['product_id'].isin(user_browsing)]
    return recommendations.head(top_n)['product_id'].tolist()

# Purchase history based recommendations
def purchase_based_recommendations(user_id, purchase_history_df, products_df, top_n=3):
    user_purchases = purchase_history_df[purchase_history_df['user_id'] == user_id]['product_id'].unique()
    if len(user_purchases) == 0:
        return products_df.sample(top_n)['product_id'].tolist()

    purchased_categories = products_df[products_df['product_id'].isin(user_purchases)]['category'].unique()
    recommendations = products_df[products_df['category'].isin(purchased_categories)]
    recommendations = recommendations[~recommendations['product_id'].isin(user_purchases)]
    if len(recommendations) == 0:
        return products_df.sample(top_n)['product_id'].tolist()
    return recommendations.sample(min(top_n, len(recommendations)))['product_id'].tolist()

# Hybrid recommendation (combining browsing and purchase history)
def hybrid_recommendation(user_id, browsing_history_df, purchase_history_df, product_features_df, products_df, top_n=3):
    browsing_recommendations = collaborative_filtering(user_id, browsing_history_df, product_features_df, top_n=top_n)
    purchase_recommendations = purchase_based_recommendations(user_id, purchase_history_df, products_df, top_n=top_n)

    # Combine and deduplicate recommendations
    all_recommendations = browsing_recommendations + purchase_recommendations
    final_recommendations = list(dict.fromkeys(all_recommendations)) # Preserve order and remove duplicates

    if len(final_recommendations) < top_n:
        remaining_count = top_n - len(final_recommendations)
        additional_recommendations = products_df[~products_df['product_id'].isin(final_recommendations)].sample(min(remaining_count, len(products_df)-len(final_recommendations)))['product_id'].tolist()
        final_recommendations.extend(additional_recommendations)

    return final_recommendations[:top_n]

# Example usage:
user_id = 1
recommendations = hybrid_recommendation(user_id, browsing_history_df, purchase_history_df, product_features_df, products_df)
print(f"Recommended products for user {user_id}: {recommendations}")