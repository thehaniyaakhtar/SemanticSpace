Lexis
=====

Lexis is an interactive semantic-space explorer built with Python, Streamlit,
Plotly, scikit-learn, PyTorch, and BERT. It visualizes lexical units, their
similarities, clusters, analogies, and contextual representations. Its local
curated corpus spans education, health, science, the environment, arts,
community, economics, food, sports, geography, history, and technology.

Features
--------

- **Semantic universe:** Explore a 3D projection of 653 lexical units from a
  152-sentence local corpus spanning 12 subject areas. The selected unit and
  its five nearest neighbours are highlighted, and the axes zoom to that
  neighbourhood; clear the selection to restore the full view.
- **Lexical-unit explorer:** Find nearby units, adjust the number of
  neighbours, inspect embedding dimensions, and view cluster membership.
- **Similarity lab:** Compare two units with cosine similarity.
- **Analogy lab:** Explore vector relationships with `A - B + C`.
- **Semantic clusters:** Group units with K-means and inspect their 3D
  projection.
- **Contextual embedding lab:** Use BERT to compare a target unit across
  sentences, visualize its contextual representations, and inspect movement
  between contexts.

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
- Static embeddings are generated locally from the curated corpus; they do not
  use a pretrained static embedding model. Results are intended for
  exploration and are less reliable than embeddings trained on a much larger
  corpus.
