import dash
from dash import html, dcc, Input, Output, State
import numpy as np
import pandas as pd
import nltk
from nltk.corpus import reuters

# --- DATA PREPARATION ---
nltk.download('reuters')
nltk.download('punkt')
nltk.download('punkt_tab')
def get_reuters_data():
    fileids = reuters.fileids()
    data = []
    # Using a subset (e.g., first 1000) for faster loading during development
    # Remove [:1000] to use the full 10,000+ documents
    for f in fileids[:1000]: 
        data.append({
            'file_id': f,
            'text': reuters.raw(f).replace('\n', ' ') # Clean newlines for display
        })
    return pd.DataFrame(data)

df = get_reuters_data()
corpus_texts = df['text'].tolist()

# --- GLOVE & VECTOR LOGIC ---
GLOVE_PATH = 'C:\\Users\\kiw00\\Documents\\work\\AIT\\NLP\\HW\\HW1\\glove.txt'

def load_glove_model(file_path, dimension=100):
    embeddings = {}
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) > dimension:
                word = "".join(parts[:-dimension])
                vector = np.array(parts[-dimension:], dtype='float32')
                embeddings[word] = vector
    return embeddings

def get_sentence_vector(sentence, model, dim=100):
    words = nltk.word_tokenize(sentence.lower())
    vectors = [model[w] for w in words if w in model]
    if not vectors:
        return np.zeros(dim)
    # Average word vectors and normalize to unit length for better dot product results
    v = np.mean(vectors, axis=0)
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v

# Load model and pre-calculate matrix
glove_model = load_glove_model(GLOVE_PATH)
# This creates a (1000, 100) matrix
corpus_matrix = np.array([get_sentence_vector(s, glove_model) for s in corpus_texts])

# --- DASH UI ---
app = dash.Dash(__name__)

app.layout = html.Div([
    html.H2("Reuters Semantic Search (GloVe)"),
    dcc.Input(id='query-box', type='text', placeholder='e.g., crude oil prices', style={'width': '50%'}),
    html.Button('Search', id='btn-search'),
    html.Hr(),
    html.Div(id='results-list')
], style={'padding': '20px'})

@app.callback(
    Output('results-list', 'children'),
    Input('btn-search', 'n_clicks'),
    State('query-box', 'value')
)
def search_reuters(n_clicks, query):
    if not query: return "Enter a query."
    
    # Vectorize query
    query_vec = get_sentence_vector(query, glove_model)
    
    # Efficient Dot Product (Matrix-Vector Multiplication)
    # Resulting 'scores' is a vector of similarities for all 1000 docs
    scores = np.dot(corpus_matrix, query_vec)
    
    # Get top 10 indices
    top_indices = np.argsort(scores)[::-1][:10]
    
    return [
        html.Div([
            html.B(f"Similarity Score: {scores[i]:.4f}"),
            html.P(corpus_texts[i][:300] + "...", style={'color': '#555'}), # Show snippet
            html.Hr()
        ]) for i in top_indices
    ]

if __name__ == '__main__':
    app.run()