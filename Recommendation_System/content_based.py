import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def content_recommend(movie_name, df, top_n=3):
    df = df.drop_duplicates(subset='Movie')

    tfidf = TfidfVectorizer()
    tfidf_matrix = tfidf.fit_transform(df['Genre'])

    similarity = cosine_similarity(tfidf_matrix)

    movie_indices = pd.Series(df.index, index=df['Movie'])

    if movie_name not in movie_indices:
        return ["Movie not found"]

    idx = movie_indices[movie_name]

    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:top_n+1]

    movie_list = [df.iloc[i[0]]['Movie'] for i in scores]

    return movie_list