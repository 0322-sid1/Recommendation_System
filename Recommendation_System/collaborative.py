import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def collaborative_recommend(user_id, df, top_n=3):
    pivot = df.pivot_table(index='UserID', columns='Movie', values='Rating').fillna(0)

    similarity = cosine_similarity(pivot)
    sim_df = pd.DataFrame(similarity, index=pivot.index, columns=pivot.index)

    if user_id not in sim_df:
        return ["User not found"]

    similar_users = sim_df[user_id].sort_values(ascending=False)[1:3].index

    movies = []

    for user in similar_users:
        movies += list(df[df['UserID'] == user]['Movie'])

    movies = list(set(movies))
    return movies[:top_n]