
import re
# to extract without punctuation
import numpy as np
from sklearn.decomposition import TruncatedSVD
# dimensionality reduction algorithm
# matrix with many columns, creates smaller represenation, preserve patterns


# --------------------------------------------------
# 1. LOCAL TRAINING CORPUS
# --------------------------------------------------

# Curated sentences provide local training data across a broad range of topics.
CORPUS = [
    "The king ruled the kingdom and governed the people.",
    "The queen ruled the kingdom beside the king.",
    "The prince was the son of the king.",
    "The princess was the daughter of the queen.",
    "The monarch lived inside the royal palace.",
    "The king wore a golden crown.",
    "The queen wore a beautiful crown.",

    "The man and woman walked through the city.",
    "The boy played with the girl in the garden.",
    "Every person is a human being.",
    "The child played with other children.",
    "A woman and man can become parents.",
    "The girl was a happy child.",

    "The computer runs different software programs.",
    "The programmer writes computer software.",
    "The internet connects computers across networks.",
    "Data travels through the computer network.",
    "The keyboard is used with a computer.",
    "Software processes information and data.",
    "The program connects to the internet.",

    "The river flows through the forest.",
    "The mountain stands above the valley.",
    "The ocean contains water and marine life.",
    "The tree grows inside the forest.",
    "Water flows from the mountain into the river.",
    "The earth contains forests, mountains and oceans.",
    "The river flows through the green valley.",

    "Love creates happiness and joy.",
    "Anger can produce sadness and fear.",
    "Happiness is associated with joy.",
    "Fear and anger are strong emotions.",
    "Love and happiness make people feel good.",
    "Sadness is an emotion experienced by humans.",
    "Joy and happiness are positive emotions.",
    "Fear is a natural human emotion.",

    "The king and queen lived in the palace.",
    "The prince wore a crown in the kingdom.",
    "The woman used a computer to write a program.",
    "The man worked with software and data.",
    "The child walked beside the river.",
    "The girl felt happiness and joy.",
    "The computer processed information from the internet.",

    "Students read books in the library and discuss their ideas.",
    "Teachers prepare lessons and help students understand difficult subjects.",
    "A classroom needs patience, curiosity, and respectful conversation.",
    "Mathematics uses numbers, patterns, proofs, and logical reasoning.",
    "A history archive preserves letters, maps, photographs, and records.",
    "Scientists share research so other people can test their findings.",
    "Learning a language takes practice, listening, reading, and conversation.",
    "An exam can measure knowledge but not every kind of ability.",
    "The school garden gives children a place to study plants.",
    "Education helps communities make informed choices.",

    "A doctor examines a patient and explains the possible treatments.",
    "Nurses monitor recovery and provide care throughout the day.",
    "Regular exercise strengthens muscles and supports heart health.",
    "Sleep helps the brain store memories and restore energy.",
    "A balanced meal can include vegetables, grains, and protein.",
    "Public health programs provide information about disease prevention.",
    "Researchers study cells to understand how the body responds to infection.",
    "Clean water and sanitation reduce the spread of illness.",
    "Stress can affect concentration, mood, and physical wellbeing.",
    "Medical teams compare evidence before recommending a treatment.",

    "Plants convert sunlight into energy through photosynthesis.",
    "The moon reflects sunlight as it moves around the earth.",
    "Gravity keeps planets and satellites in their orbits.",
    "A microscope reveals structures too small for the human eye.",
    "Chemical reactions rearrange atoms and release or absorb energy.",
    "Scientists measure temperature, pressure, and motion during an experiment.",
    "A fossil provides evidence about life in an ancient environment.",
    "The ocean currents carry heat across the planet.",
    "Weather forecasts combine observations with computer models.",
    "A telescope collects light from distant stars and galaxies.",

    "Renewable energy comes from sunlight, wind, and flowing water.",
    "Solar panels convert light into electricity for homes and businesses.",
    "Wind turbines generate power when moving air turns their blades.",
    "Forests absorb carbon and provide shelter for many species.",
    "Plastic waste can travel from city streets into the ocean.",
    "Farmers protect soil by rotating crops and planting cover plants.",
    "A drought reduces water supplies for farms and nearby communities.",
    "Wetlands filter water and provide habitat for birds and fish.",
    "Recycling materials can reduce the need for new raw resources.",
    "Cities plant trees to create shade and improve local air quality.",

    "Writers use language to tell stories and explore difficult questions.",
    "A painter mixes color to create contrast, depth, and movement.",
    "Musicians practice rhythm and melody before performing together.",
    "The audience listened quietly as the orchestra played.",
    "A photograph can preserve a moment and change how people remember it.",
    "Actors interpret a script through voice, gesture, and expression.",
    "The museum displays sculpture, textiles, and paintings from many periods.",
    "Architecture combines structure, materials, function, and beauty.",
    "Poetry uses sound and imagery to express complex feelings.",
    "A film editor arranges scenes to shape the pace of a story.",

    "Local councils plan public services and maintain shared spaces.",
    "Volunteers organize a food drive for families in the neighborhood.",
    "A community center offers classes, support, and a place to meet.",
    "Journalists verify sources before publishing a report.",
    "Courts review evidence and apply laws to resolve disputes.",
    "Libraries make knowledge and technology available to the public.",
    "People vote to choose representatives and influence public policy.",
    "Clear communication can help neighbors resolve a disagreement.",
    "Public transport connects residents with jobs, schools, and services.",
    "Emergency workers coordinate their response during a storm.",

    "A small business tracks its costs, sales, and monthly income.",
    "Markets connect people who produce goods with people who need them.",
    "A budget helps a household plan spending and savings.",
    "Workers share skills to design, build, and deliver a product.",
    "Customers compare quality, price, and service before making a purchase.",
    "A cooperative allows its members to share decisions and responsibilities.",
    "Trade moves food, materials, and technology between regions.",
    "An unexpected shortage can increase the price of essential goods.",
    "Reliable accounting records help an organization understand its finances.",
    "Entrepreneurs test an idea before investing in a new service.",

    "Bread dough rises when yeast produces gas during fermentation.",
    "A chef seasons the soup with herbs, pepper, and a little salt.",
    "Fresh fruit provides flavor, fiber, and useful nutrients.",
    "Rice grows in flooded fields across many warm regions.",
    "The bakery prepares pastries early each morning.",
    "A recipe lists ingredients and describes each cooking step.",
    "Families share traditional meals during festivals and celebrations.",
    "Refrigeration keeps many foods fresh for a longer time.",
    "Coffee beans are roasted to develop their aroma and flavor.",
    "A market stall sells local cheese, vegetables, and honey.",

    "Athletes train regularly to improve strength, speed, and coordination.",
    "The team passed the ball carefully before taking a shot.",
    "A referee applies the rules and keeps the match fair.",
    "Swimming builds endurance while using muscles across the body.",
    "The runner paced herself through the first half of the race.",
    "Climbers check their equipment before starting the ascent.",
    "Chess players consider several possible moves before choosing one.",
    "A coach reviews the game and helps the team improve.",
    "Cyclists wear helmets and use lights when riding after sunset.",
    "Practice helps musicians and athletes perform under pressure.",

    "A map shows roads, rivers, borders, and the shape of the land.",
    "The railway follows a valley between the hills.",
    "Coastal towns depend on fishing, tourism, and busy ports.",
    "People migrate to find safety, education, or new opportunities.",
    "Ancient trade routes connected distant cities and cultures.",
    "A bridge allows traffic to cross the river safely.",
    "Mountain communities adapt their homes to cold weather and steep terrain.",
    "Languages change as people travel and exchange ideas.",
    "A city district can include homes, shops, parks, and workshops.",
    "Historians compare documents to understand how an event unfolded.",

    "Engineers test a design before building a full-scale machine.",
    "A secure password protects an account from unauthorized access.",
    "Software developers review code and fix errors before a release.",
    "A database organizes information so it can be searched efficiently.",
    "Robots use sensors to detect objects and navigate a room.",
    "Encryption protects messages as they travel across a network.",
    "Digital maps use location data to suggest a faster route.",
    "Accessible websites work with keyboards and screen readers.",
    "A battery stores energy that a device can use later.",
    "Careful testing helps a team find problems before launch."
]


# --------------------------------------------------
# 2. TEXT PREPROCESSING
# --------------------------------------------------

# removed during pre processing
STOP_WORDS = {
    "the", "a", "an", "and", "or", "is", "was",
    "were", "in", "on", "of", "to", "with", "from",
    "through", "beside", "inside", "into", "can",
    "be", "are", "used", "every", "other", "as", "at",
    "by", "for", "it", "its", "their", "they", "them",
    "this", "that", "these", "those", "who", "which",
    "when", "where", "while", "during", "before", "after",
    "than", "then", "there", "here", "about",
    "our", "your", "his", "her", "she", "he", "we",
    "you", "i", "my", "but", "if", "so"
}

# accept collection of sentences
def preprocess_corpus(corpus):
    tokenized_sentences = []
    # store processed sentecnce
    for sentence in corpus:
        tokens = re.findall(
            r"[a-z]+",
            # tokenize
            sentence.lower()
        )

        tokens = [
            token for token in tokens
            if token not in STOP_WORDS
        ]
        # remove stop words

        tokenized_sentences.append(tokens)
    return tokenized_sentences


# --------------------------------------------------
# 3. BUILD WORD CO-OCCURRENCE MATRIX
# --------------------------------------------------

def build_cooccurrence_matrix(
    # coocurrance: 2 words appear near each other with specified context
    sentences,
    # preprocessed sentences
    window_size=3
    # how many words around the current word to examine
):

    vocabulary = sorted({
        word
        for sentence in sentences
        for word in sentence
    })
    # iterate through every sentence, every word within that sentence
    # create a set to remove duplicates
    # arrange the vocab aplhab

    word_to_index = {
        word: index
        for index, word in enumerate(vocabulary)
    }
    # assign an index to every word
    # a matrix works with numerical rows and cols indices not words

    # initilize the matrix
    # rows and cols represent words
    size = len(vocabulary)

    cooccurrence = np.zeros(
        (size, size),
        dtype=np.float64
    )

    # count neighboring words
    for sentence in sentences:
        for i, word in enumerate(sentence):
            word_index = word_to_index[word]
            start = max(0, i - window_size)
            end = min(len(sentence), i + window_size + 1)
            for j in range(start, end):
                if i == j:
                    continue
                context_word = sentence[j]
                context_index = word_to_index[context_word]
                distance = abs(i - j)
                cooccurrence[
                    word_index,
                    context_index
                ] += 1.0 / distance

    return vocabulary, cooccurrence


# --------------------------------------------------
# 4. CALCULATE PPMI
# --------------------------------------------------


# some words are repeated a lot because they are common words in the corpus
def calculate_ppmi(cooccurrence):
# positive pointwise mutual information
    total = cooccurrence.sum()
    # calculate total count
    # adds all values in the cooccurence matrix

    row_sums = cooccurrence.sum(axis=1)
    col_sums = cooccurrence.sum(axis=0)

    denominator = np.outer(
        row_sums,
        col_sums
    )

    # avoid division by 0
    denominator = np.maximum(
        denominator,
        1e-10
    )

    probabilities = (
        cooccurrence * total
    ) / denominator

    ppmi = np.maximum(
        np.log(np.maximum(probabilities, 1e-10)),
        0
    )

    return ppmi


# --------------------------------------------------
# 5. REDUCE DIMENSIONS FOR VISUALIZATION
# --------------------------------------------------
# dimensionality reduction using SVD

def create_latent_embeddings(ppmi):
    vocabulary_size = ppmi.shape[0]

    dimensions = min(100, vocabulary_size - 1)

    if dimensions < 1:
        raise ValueError("Not enough words to create embeddings.")

    embedding_reducer = TruncatedSVD(
        n_components=dimensions,
        random_state=42
    )

    embeddings = embedding_reducer.fit_transform(ppmi)

    return embeddings


def reduce_dimensions(embeddings):
    vocabulary_size = embeddings.shape[0]
    available_dimensions = embeddings.shape[1]

    dimensions = min(3, vocabulary_size - 1, available_dimensions)

    if dimensions < 1:
        raise ValueError("Not enough data to create a 3D projection.")

    reducer = TruncatedSVD(
        n_components=dimensions,
        random_state=42
    )

    reduced = reducer.fit_transform(embeddings)

    if dimensions < 3:
        coordinates = np.zeros((vocabulary_size, 3))
        coordinates[:, :dimensions] = reduced
    else:
        coordinates = reduced

    return coordinates, reducer


def load_static_embeddings():
    tokenized = preprocess_corpus(CORPUS)

    vocabulary, cooccurrence = build_cooccurrence_matrix(tokenized)

    ppmi = calculate_ppmi(cooccurrence)

    embeddings = create_latent_embeddings(ppmi)

    coordinates, reducer = reduce_dimensions(embeddings)

    records = []

    for index, word in enumerate(vocabulary):
        records.append({
            "word": word,
            "x": coordinates[index, 0],
            "y": coordinates[index, 1],
            "z": coordinates[index, 2],
            "vector": embeddings[index]
        })

    return records, vocabulary, ppmi, reducer