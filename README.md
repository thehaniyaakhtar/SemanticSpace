Lexis
=====

Lexis is an interactive semantic-space explorer built with Python, Streamlit,
Plotly, scikit-learn, PyTorch, and BERT. It visualizes lexical units, their
similarities, clusters, analogies, and contextual representations. Its local
curated corpus spans education, health, science, the environment, arts,
community, economics, food, sports, geography, history, and technology.

Features
--------

- 3D universe of static embedding coordinates with a closer default camera and
  subtle, labeled latent-dimension axes
- Lexical-unit exploration and nearest-neighbour search
- Cosine similarity comparisons
- Vector-space analogy experiments
- K-means semantic clustering
- Contextual BERT embeddings

Setup
-----

Create or activate a Python environment, then install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Run the application:

```powershell
streamlit run app.py
```

Notes
-----

- The first run of the contextual lab may download the BERT model.
- Static embeddings are generated from the local curated corpus. They are
  intended for exploration and are less reliable than embeddings trained on a
  much larger external corpus.
