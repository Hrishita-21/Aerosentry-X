import re
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk import pos_tag, RegexpParser, CFG
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Ensure required NLTK corpora are available offline/auto-downloaded safely
def ensure_nltk_data():
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
    ]
    for path, pkg in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass

ensure_nltk_data()

stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()
vader = SentimentIntensityAnalyzer()

try:
    STOP_WORDS = set(stopwords.words("english"))
except Exception:
    STOP_WORDS = {"the", "a", "an", "in", "on", "at", "for", "to", "of", "and", "is", "was", "with", "by"}

# Domain Lexicon for Aviation Entity & Symptom Extraction (Rule + Linguistic Hybrid)
AVIATION_ONTOLOGY_MAP = {
    "vibration": "LatentSymptom:EngineVibration",
    "shaking": "LatentSymptom:EngineVibration",
    "rough": "LatentSymptom:EngineVibration",
    "roughness": "LatentSymptom:EngineVibration",
    "shudder": "LatentSymptom:EngineVibration",
    "rumble": "LatentSymptom:EngineVibration",
    "oscillating": "LatentSymptom:EngineVibration",
    "engine": "Component:PropulsionSystem",
    "cfm56": "Component:PropulsionSystem",
    "fuel": "Component:FuelMeteringSystem",
    "nozzle": "Component:FuelMeteringSystem",
    "hydraulic": "Component:HydraulicSystem",
    "flap": "Component:FlightControls",
    "wind": "Environment:WeatherShear",
    "shear": "Environment:WeatherShear",
    "crosswind": "Environment:WeatherShear",
    "turbulence": "Environment:WeatherShear",
    "radio": "System:AvionicsComm",
    "frequency": "System:AvionicsComm",
    "readback": "System:AvionicsComm",
}

def soundex(word: str) -> str:
    """Unit I/II: Phonetic algorithm for noisy OCR / phonetic code matching."""
    word = re.sub(r"[^A-Za-z]", "", word).upper()
    if not word:
        return "0000"
    first = word[0]
    mappings = {
        "BFPV": "1", "CGJKQSXZ": "2", "DT": "3",
        "L": "4", "MN": "5", "R": "6"
    }
    encoded = [first]
    prev_code = ""
    for ch in word[1:]:
        code = ""
        for k, v in mappings.items():
            if ch in k:
                code = v
                break
        if code and code != prev_code:
            encoded.append(code)
        prev_code = code
    return ("".join(encoded) + "0000")[:4]

def extract_aviation_codes(text: str) -> dict:
    """Unit II: Regex extraction for flight levels, altitudes, aircraft models, and numeric telemetry."""
    flight_levels = re.findall(r"\bFL\d{2,3}\b", text)
    altitudes = re.findall(r"\b\d{3,5}\s?(?:feet|ft|knots)\b", text, flags=re.IGNORECASE)
    aircraft = re.findall(r"\b(?:B737-MAX8|B737-800|B737|B777-300|A320|A321)\b", text)
    return {
        "flight_levels": flight_levels,
        "measurements": altitudes,
        "aircraft_codes": aircraft
    }

def syntactic_chunk_and_cfg(tokens_with_pos):
    """Unit III: Noun-Phrase Chunking + Context-Free Grammar (CFG) demonstration."""
    grammar_np = r"NP: {<DT>?<JJ.*>*<NN.*>+}"
    chunk_parser = RegexpParser(grammar_np)
    tree = chunk_parser.parse(tokens_with_pos)
    noun_phrases = [
        " ".join(leaf[0] for leaf in subtree.leaves())
        for subtree in tree.subtrees(filter=lambda t: t.label() == "NP")
    ]

    # Simple Context-Free Grammar (CFG) parse check on abstract aviation frame
    cfg_grammar = CFG.fromstring("""
        S -> COMP SYMPT PHASE
        COMP -> 'engine' | 'hydraulic' | 'radio' | 'fuel'
        SYMPT -> 'vibration' | 'roughness' | 'shaking' | 'drop' | 'lost'
        PHASE -> 'climb' | 'cruise' | 'approach' | 'takeoff' | 'descent' | 'ground'
    """)
    parser = nltk.ChartParser(cfg_grammar)
    matched_words = [w.lower() for w, _ in tokens_with_pos]
    comp = next((w for w in matched_words if w in ["engine", "hydraulic", "radio", "fuel"]), None)
    sympt = next((w for w in matched_words if w in ["vibration", "roughness", "shaking", "drop", "lost"]), None)
    phase = next((w for w in matched_words if w in ["climb", "cruise", "approach", "takeoff", "descent", "ground"]), None)
    cfg_tree = None
    if comp and sympt and phase:
        trees = list(parser.parse([comp, sympt, phase]))
        if trees:
            cfg_tree = str(trees[0])

    return {
        "noun_phrases": noun_phrases,
        "cfg_parse_tree": cfg_tree or "No strict 3-tuple CFG match (fallback to dependency frame)"
    }

def get_wordnet_hypernyms(word: str):
    """Unit IV: Lexical Semantics via WordNet Synsets."""
    try:
        synsets = wordnet.synsets(word)
        if not synsets:
            return []
        hypernyms = synsets[0].hypernyms()
        return [h.name().split(".")[0] for h in hypernyms]
    except Exception:
        return []

def analyze_narrative_linguistics(text: str) -> dict:
    """Full Classical -> Morphological -> Syntactic -> Lexical -> Sentiment pipeline."""
    cleaned = re.sub(r"[^a-zA-Z0-9\s-]", " ", text.lower())
    try:
        tokens = word_tokenize(cleaned)
    except Exception:
        tokens = cleaned.split()

    filtered_tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]
    stems = [stemmer.stem(t) for t in filtered_tokens]
    try:
        lemmas = [lemmatizer.lemmatize(t) for t in filtered_tokens]
    except Exception:
        lemmas = filtered_tokens

    try:
        pos_tags = pos_tag(filtered_tokens)
    except Exception:
        pos_tags = [(t, "NN") for t in filtered_tokens]

    syntax_info = syntactic_chunk_and_cfg(pos_tags)
    regex_codes = extract_aviation_codes(text)

    # Canonical Concept Normalization (Solving the "vibration" vs "shaking" vs "rough" problem)
    canonical_concepts = sorted(list({
        AVIATION_ONTOLOGY_MAP[lemma]
        for lemma in lemmas
        if lemma in AVIATION_ONTOLOGY_MAP
    }))

    # Phonetic signatures for key domain tokens
    phonetics = {t: soundex(t) for t in filtered_tokens[:6]}

    # WordNet expansion for first domain term
    wordnet_links = {}
    for lemma in lemmas:
        if lemma in AVIATION_ONTOLOGY_MAP:
            wordnet_links[lemma] = get_wordnet_hypernyms(lemma)

    # Sentiment Analysis (TextBlob + VADER - Unit IV)
    tb_polarity = round(TextBlob(text).sentiment.polarity, 3)
    vader_scores = vader.polarity_scores(text)

    return {
        "cleaned_text": " ".join(lemmas),
        "tokens": filtered_tokens,
        "stems": stems,
        "lemmas": lemmas,
        "pos_tags": pos_tags[:10],
        "phonetic_soundex": phonetics,
        "regex_extractions": regex_codes,
        "syntax": syntax_info,
        "canonical_concepts": canonical_concepts,
        "wordnet_hypernyms": wordnet_links,
        "sentiment": {
            "textblob_polarity": tb_polarity,
            "vader_compound": vader_scores["compound"]
        }
    }
