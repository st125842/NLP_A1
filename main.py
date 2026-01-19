import dash
from dash import html, dcc, Input, Output, State
import numpy as np

# --- CONFIGURATION ---
GLOVE_PATH = 'C:\\Users\\kiw00\\Documents\\work\\AIT\\NLP\\HW\\HW1\\glove.txt'
DIMENSION = 100 

def load_glove_vocabulary(file_path, dimension=100):
    print("Loading GloVe Vocabulary...")
    words = []
    vectors = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) > dimension:
                word = "".join(parts[:-dimension])
                # We normalize vectors immediately for faster/better dot product calculation
                vector = np.array(parts[-dimension:], dtype='float32')
                norm = np.linalg.norm(vector)
                if norm > 0:
                    words.append(word)
                    vectors.append(vector / norm)
                    
    print(f"Done. {len(words)} words loaded.")
    return words, np.array(vectors)

# Load the "Corpus" (which is the GloVe word list)
vocab_words, vocab_matrix = load_glove_vocabulary(GLOVE_PATH, DIMENSION)

# --- DASH APP ---
app = dash.Dash(__name__)

app.layout = html.Div([
    html.H2("GloVe Vocabulary Semantic Search"),
    html.P("Search through the pre-trained GloVe corpus vocabulary to find related terms."),
    html.Div([
        dcc.Input(id='query-input', type='text', placeholder='Enter a word (e.g., "apple")', style={'width': '60%'}),
        html.Button('Find Similar Words', id='search-btn', n_clicks=0),
    ]),
    html.Hr(),
    html.Div(id='results-area')
], style={'padding': '30px', 'fontFamily': 'sans-serif'})

@app.callback(
    Output('results-area', 'children'),
    Input('search-btn', 'n_clicks'),
    State('query-input', 'value')
)
def find_similar(n_clicks, query):
    if not query:
        return "Please enter a word."

    query = query.lower().strip()
    
    # Check if the word exists in our GloVe corpus
    if query not in vocab_words:
        return f"The word '{query}' was not found in the GloVe vocabulary."

    # Get the vector for the query word
    query_idx = vocab_words.index(query)
    query_vec = vocab_matrix[query_idx]

    # 1) Compute Dot Product against the entire vocabulary matrix
    # Since vectors are normalized, dot product = cosine similarity
    similarities = np.dot(vocab_matrix, query_vec)

    # 2) Get top 11 (the first one will be the word itself)
    top_indices = np.argsort(similarities)[::-1][:11]

    results = []
    for idx in top_indices:
        word = vocab_words[idx]
        score = similarities[idx]
        if word == query: continue # Skip the exact match
        
        results.append(html.Div([
            html.Span(f"{word}", style={'fontWeight': 'bold', 'fontSize': '18px'}),
            html.Span(f" (Similarity: {score:.4f})", style={'color': 'gray', 'marginLeft': '10px'}),
            html.Br()
        ], style={'marginBottom': '10px'}))

    return results

if __name__ == '__main__':
    app.run(debug=True)