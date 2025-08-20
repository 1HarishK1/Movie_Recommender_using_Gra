
import gradio as gr
import pandas as pd
import torch
import numpy as np
from sentence_transformers import SentenceTransformer, util

# Load model and data
modelpath=r"C:\Users\2319798\Downloads\Movie_Recommender\My_model"
model = SentenceTransformer(modelpath)
df = pd.read_csv(r"C:\Users\2319798\Downloads\Movie_Recommender\MovieDB.csv")

df['poster']=np.where(df['poster']!="N/A",df['poster'].str.split("'").str[1]+"&fife=w800",df['poster'])
df['poster']=df['poster'].fillna(r"C:\Users\2319798\Downloads\Movie_Recommender\no_cover.png")
# Prepare corpus
df["combined_text"] = df["Storyline"] + " The Genre of this Movie is " + df["cleaned_genres"] + "."
corpus_embeddings = model.encode(df["combined_text"].tolist(), convert_to_tensor=True)

# Recommendation function
def recommend_movies(query):
    query_embedding = model.encode(query, convert_to_tensor=True)
    results = util.semantic_search(query_embedding, corpus_embeddings, top_k=16)[0]

    images = []
    for result in results:
        row = df.iloc[result['corpus_id']]
        poster_url = row['poster']
        caption = f"{row['title']} (⭐ {row['Imdb_ratings']})\n{row['Storyline']}"
        images.append((poster_url,caption))
    return images



with gr.Blocks() as demo:
    gr.Markdown("## Movie Recommendations")
    with gr.Row():
        search = gr.Textbox(label="Search",placeholder="share your thoughts about your movie interests")
        btn = gr.Button("Find Recommendations")
    output=gr.Gallery(label="Recommendations",columns=4,rows=4,object_fit='contain',height='auto')
    btn.click(fn=recommend_movies, inputs=search, outputs=output)

if __name__ == "__main__":
    demo.launch()
