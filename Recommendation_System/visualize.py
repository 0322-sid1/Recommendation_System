import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer


def plot_similarity(df):
    df_unique = df.drop_duplicates('Movie')

    tfidf = TfidfVectorizer()
    tfidf_matrix = tfidf.fit_transform(df_unique['Genre'])

    sim = cosine_similarity(tfidf_matrix)

    plt.figure(figsize=(10, 8))
    sns.heatmap(sim, xticklabels=df_unique['Movie'], yticklabels=df_unique['Movie'])
    plt.title("Movie Similarity Matrix")

    return plt