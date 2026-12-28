import json

import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Turn '[{"id": 1, "name": "Science Fiction"}]' into 'ScienceFiction'
def get_names(text):
    return " ".join(item["name"].replace(" ", "") for item in json.loads(text))


@st.cache_resource
def load_model():
    data = pd.read_csv("clean_movies.csv")
    data["clean_text"] = data["clean_text"].fillna("")

    # Combine plot, genres and keywords (genres and keywords count twice)
    genres = data["genres"].apply(get_names)
    keywords = data["keywords"].apply(get_names)
    tags = data["clean_text"] + (" " + genres) * 2 + (" " + keywords) * 2

    vectorizer = TfidfVectorizer(max_features=10000, stop_words="english")
    matrix = vectorizer.fit_transform(tags)

    return data, cosine_similarity(matrix)


data, similarity_matrix = load_model()


def recommend(movie_name):
    movie_index = data[data["title"] == movie_name].index[0]

    scores = sorted(
        enumerate(similarity_matrix[movie_index]),
        key=lambda x: x[1],
        reverse=True,
    )

    return [data.iloc[i]["title"] for i, _ in scores if i != movie_index][:5]


st.title("Movie Recommendation System")
st.write("Select a movie and get similar movie recommendations.")

movie_name = st.selectbox("Select a movie:", data["title"].values)

if st.button("Recommend Movies"):
    st.subheader("Recommended Movies")

    for movie in recommend(movie_name):
        st.write(movie)
