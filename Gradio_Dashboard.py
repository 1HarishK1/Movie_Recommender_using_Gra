
import gradio as gr
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")
df = pd.read_csv(r"C:\Users\2319798\Downloads\Movie_Recommender\FullyProcessed_MDB.csv")
list_of_storylines = df["Storyline"] + " The Genre of this Movie is " + df["cleaned_genres"] + "."
corpus_embeddings = model.encode(list(list_of_storylines), convert_to_tensor=True)

def search_algorithm(search):
    query_embedding = model.encode(search, convert_to_tensor=True)
    results = util.semantic_search(query_embedding, corpus_embeddings, top_k=10)
    matched_rows = [df.iloc[match['corpus_id']] for match in results[0]]
    similar_df = pd.DataFrame(matched_rows)[["title", "Storyline", "Imdb_ratings"]]
    return similar_df

with gr.Blocks() as demo:
    gr.Markdown("## Movie Recommendations")
    search = gr.Textbox(name="Search",placeholder="Describe your movie interests")
    table = gr.Dataframe(headers=["Title", "Storyline", "IMDb Rating"], datatype=["str", "str", "number"])
    btn = gr.Button("confirm")
    btn.click(fn=search_algorithm, inputs=search, outputs=table)

demo.launch()
