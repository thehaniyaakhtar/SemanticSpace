Lexis (SemanticSpace)
=====================

Lexis is an interactive semantic-space explorer built with Python, Streamlit,
Plotly, scikit-learn, PyTorch, and BERT. It visualizes lexical units, their
similarities, clusters, analogies, and contextual representations. Its local
curated corpus spans education, health, science, the environment, arts,
community, economics, food, sports, geography, history, and technology.

**[Live demo](https://thehaniyaakhtar-semanticspace-app-2gltac.streamlit.app/)**

**Built with:** Python, NumPy, scikit-learn, PyTorch, Hugging Face Transformers (BERT), Streamlit, Plotly

![Analogy lab showing that king minus man plus woman is closest to queen](docs/screenshot.png)

Features
--------

- **Semantic universe:** a 3D map of 653 words. Choose one to zoom to it and its
  five nearest neighbours.
- **Explorer:** a word's neighbours and the group it belongs to.
- **Similarity:** compare any two words.
- **Analogy:** `king - man + woman` gives `queen`, learned from only 152 sentences.
- **Clusters:** words grouped with K-means, each group named after its most
  central words.
- **Contextual lab:** see how BERT tells a river *bank* from a money *bank*, with
  every pair of sentences compared.

How it works
------------

The word vectors are built from scratch rather than downloaded:

1. Count how often words appear near each other, with closer words counting more.
2. Turn the counts into PPMI scores, which show when two words appear together
   more than chance would suggest.
3. Reduce them to 100 dimensions with SVD, and to 3 for the map.

These vectors give each word one fixed position. BERT gives a word a different
vector in every sentence, which is what the contextual lab shows.

Setup
-----

Create or activate a Python environment, then install dependencies:

```bash
git clone https://github.com/thehaniyaakhtar/SemanticSpace.git
cd SemanticSpace
python -m pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

Notes
-----

- The first run of the contextual lab may download the BERT model.
- Static embeddings are generated locally from the curated corpus; they do not
  use a pretrained static embedding model. Results are intended for
  exploration and are less reliable than embeddings trained on a much larger
  corpus.

Test
----

```bash
python -m unittest discover -s tests
```
