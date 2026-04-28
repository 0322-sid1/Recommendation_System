from content_based import content_recommend
from collaborative import collaborative_recommend


def hybrid_recommend(user_id, movie_name, df):
    content = content_recommend(movie_name, df, top_n=5)
    collab = collaborative_recommend(user_id, df, top_n=5)

    final = list(dict.fromkeys(content + collab))  # remove duplicates

    return final[:5]