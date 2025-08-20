import gradio as gr
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer, util

# Load model and data
model = SentenceTransformer("all-MiniLM-L6-v2")
df = pd.read_csv(r"C:\Users\2319798\Downloads\Movie_Recommender\FullyProcessed_MDB.csv")
list_of_storylines = df["Storyline"] + " The Genre of this Movie is " + df["cleaned_genres"] + "."
corpus_embeddings = model.encode(list(list_of_storylines), convert_to_tensor=True)

# Search function
def search_algorithm(search):
    query_embedding = model.encode(search, convert_to_tensor=True)
    results = util.semantic_search(query_embedding, corpus_embeddings, top_k=6)
    matched_rows = [df.iloc[match['corpus_id']] for match in results[0]]
    similar_df = pd.DataFrame(matched_rows)

    # Return plain strings for Markdown components
    return [
        f"**{row['title']}** (⭐ {row['Imdb_ratings']})\n\n{row['Storyline']}"
        for _, row in similar_df.iterrows()
    ]

# Gradio UI
with gr.Blocks() as demo:
    gr.Markdown("## Movie Recommendations")
    search = gr.Textbox(placeholder="Describe your movie interests")
    btn = gr.Button("Search")

    # Create 6 Markdown placeholders in a 2x3 layout
    with gr.Row():
        with gr.Column():
            card1 = gr.Markdown()
            card2 = gr.Markdown()
            card3 = gr.Markdown()
        with gr.Column():
            card4 = gr.Markdown()
            card5 = gr.Markdown()
            card6 = gr.Markdown()

    cards = [card1, card2, card3, card4, card5, card6]
    btn.click(fn=search_algorithm, inputs=search, outputs=cards)

demo.launch()
