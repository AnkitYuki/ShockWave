import json
import random
from transformers import AutoTokenizer

DATASET_SIZES = [1000, 3000, 10000]
TARGET_INPUT_TOKENS = 1000

# Native language definitions and instructions
LANG_CONFIG = [
    {
        "name": "French",
        "code": "fra_Latn",
        "ratio": 0.35,
        "system": "Vous êtes un assistant IA hautement qualifié spécialisé dans l'analyse linguistique approfondie, la synthèse de données et la rédaction détaillée en français. Fournissez des explications complètes et exhaustives.",
        "user_prefix": "Veuillez analyser le texte suivant en détail. Fournissez une analyse explicative étape par étape, une synthèse grammaticale et un examen approfondi des concepts clés abordés pour exploiter pleinement le contexte :\n\n"
    },
    {
        "name": "Spanish",
        "code": "spa_Latn",
        "ratio": 0.35,
        "system": "Eres un asistente de IA altamente experimentado especializado en análisis lingüístico profundo, síntesis de datos y redacción detallada en español. Proporciona explicaciones exhaustivas y completas.",
        "user_prefix": "Por favor, analiza el siguiente texto en detalle. Proporciona un análisis explicativo paso a paso, un desglose gramatical y un examen exhaustivo de los conceptos clave tratados para aprovechar al máximo el contexto:\n\n"
    },
    {
        "name": "Marathi",
        "code": "mar_Deva",
        "ratio": 0.15,
        "system": "तुम्ही मराठी भाषेतील सखोल भाषावैज्ञानिक विश्लेषण, माहितीचे संश्लेषण आणि विस्तृत लेखनात तज्ज्ञ असलेले एक उच्च-क्षमता असलेले AI सहाय्यक आहात. कृपया सर्वसमावेशक आणि सविस्तर स्पष्टीकरण द्या.",
        "user_prefix": "कृपया खालील मजकुराचे सविस्तर विश्लेषण करा. पूर्ण संदर्भाचा वापर करण्यासाठी टप्प्याटप्प्याने स्पष्टीकरण, व्याकरणदृष्ट्या विश्लेषण आणि मुख्य संकल्पनांचे विस्तृत स्पष्टीकरण प्रदान करा:\n\n"
    },
    {
        "name": "Hindi",
        "code": "hin_Deva",
        "ratio": 0.15,
        "system": "आप एक उच्च-क्षमता वाले एआई सहायक हैं जो हिंदी में गहन भाषाई विश्लेषण, सूचना के संश्लेषण और विस्तृत लेखन में विशेषज्ञता रखते हैं। कृपया व्यापक और विस्तृत व्याख्या प्रदान करें।",
        "user_prefix": "कृपया निम्नलिखित पाठ का विस्तार से विश्लेषण करें। पूर्ण संदर्भ का उपयोग करने के लिए चरण-दर-चरण व्याख्या, व्याकरणिक विश्लेषण और प्रमुख अवधारणाओं का गहन विश्लेषण प्रदान करें:\n\n"
    }
]

# High-entropy native text seeds across multiple domains for procedural generation
DOMAINS = {
    "fra_Latn": [
        "L'évolution des systèmes d'intelligence artificielle modernes repose sur des architectures neuronales complexes.",
        "La philosophie des Lumières a profondément transformé la pensée politique et sociale en Europe au XVIIIe siècle.",
        "Les mécanismes de régulation économique globale nécessitent une compréhension précise des marchés financiers.",
        "La conservation de la biodiversité marine est un enjeu écologique majeur face au changement climatique mondial.",
        "L'exploration spatiale contemporaine combine l'ingénierie de pointe et l'analyse astrophysique avancée."
    ],
    "spa_Latn": [
        "El desarrollo de modelos de lenguaje avanzados representa un hito fundamental en la inteligencia artificial.",
        "La historia de las civilizaciones precolombinas muestra una rica diversidad cultural y arquitectónica fascinante.",
        "Los análisis macroeconómicos actuales evalúan la volatilidad de los mercados y las políticas monetarias.",
        "La protección de los ecosistemas forestales es vital para garantizar la estabilidad climática del planeta.",
        "La investigación física moderna busca unificar las teorías cuánticas con la relatividad general."
    ],
    "mar_Deva": [
        "आधुनिक तंत्रज्ञानाच्या युगात कृत्रिम बुद्धिमत्ता आणि डेटा सायन्सचे महत्त्व अत्यंत वेगाने वाढत आहे.",
        "महाराष्ट्राचा इतिहास, संस्कृती आणि सामाजिक सुधारणांची परंपरा ही अत्यंत समृद्ध आणि प्रेरणादायी आहे.",
        "पर्यावरण संवर्धन आणि हवामान बदलाच्या आव्हानांचा सामना करण्यासाठी शाश्वत विकासाची गरज आहे.",
        "आर्थिक धोरणे आणि जागतिक व्यापाराचा देशाच्या प्रगतीवर आणि रोजगारावर थेट परिणाम होतो.",
        "वैज्ञानिक संशोधन आणि वैद्यकीय क्षेत्रातील नवीन शोध मानवी जीवनमान अधिक समृद्ध करत आहेत."
    ],
    "hin_Deva": [
        "आधुनिक आर्टिफिशियल इंटेलिजेंस और मशीन लर्निंग प्रौद्योगिकियां वैश्विक उद्योगों को नया आकार दे रही हैं।",
        "भारतीय इतिहास, दर्शन और सामाजिक चेतना का अध्ययन मानव सभ्यता के विकास को समझने में मदद करता है।",
        "पर्यावरण संरक्षण और सतत विकास लक्ष्य भविष्य की पीढ़ियों के कल्याण के लिए अत्यंत आवश्यक हैं।",
        "वैश्विक अर्थव्यवस्था और वित्तीय बाजारों का विश्लेषण नीतियों के प्रभावी कार्यान्वयन में सहायक होता है।",
        "अंतरिक्ष अनुसंधान और भौतिकी के नए सिद्धांत ब्रह्मांड की गहन समझ प्रदान कर रहे हैं।"
    ]
}

def generate_native_text_block(lang_code, prompt_id, needed_length_est=5000):
    """Procedurally synthesizes unique, coherent native passages locally in memory."""
    rng = random.Random(prompt_id + hash(lang_code))
    seeds = DOMAINS[lang_code]
    
    paragraphs = []
    current_length = 0
    
    # Connectors to build complex multi-clause paragraphs
    connectors = {
        "fra_Latn": [" De plus,", " En outre,", " Par conséquent,", " Dans ce contexte,", " Il est essentiel de noter que,"],
        "spa_Latn": [" Además,", " Por lo tanto,", " En este sentido,", " Asimismo,", " Es fundamental señalar que,"],
        "mar_Deva": [" याशिवाय,", " त्यामुळे,", " या संदर्भात,", " हे लक्षात घेणे महत्त्वाचे आहे की,", " परिणामी,"],
        "hin_Deva": [" इसके अलावा,", " इसलिए,", " इस संदर्भ में,", " यह ध्यान रखना महत्वपूर्ण है कि,", " इसके परिणामस्वरूप,"]
    }

    p_idx = 1
    while current_length < needed_length_est:
        seed = rng.choice(seeds)
        conn = rng.choice(connectors[lang_code])
        num_fact = rng.randint(1000, 99999)
        
        if "Deva" in lang_code:
            passage = f"विभाग {p_idx} (संदर्भ कोड #{num_fact}): {seed}{conn} हे विश्लेषण सखोल अभ्यासावर आधारित आहे."
        elif "fra_Latn" in lang_code:
            passage = f"Section {p_idx} (Réf #{num_fact}): {seed}{conn} cette analyse repose sur des recherches approfondies."
        else:
            passage = f"Sección {p_idx} (Ref #{num_fact}): {seed}{conn} este análisis se basa en investigaciones detalladas."
            
        paragraphs.append(passage)
        current_length += len(passage)
        p_idx += 1
        
    return " ".join(paragraphs)

def calibrate_prompt_to_1000_tokens(tokenizer, lang_cfg, prompt_id):
    """Trims/expands native text so total input = EXACTLY 1,000 Llama-3 tokens."""
    system_prompt = lang_cfg["system"]
    user_prefix = lang_cfg["user_prefix"]
    code = lang_cfg["code"]

    base_text = f"system: {system_prompt}\nuser: {user_prefix}\n"
    base_tokens_count = len(tokenizer.encode(base_text))
    needed_chunk_tokens = TARGET_INPUT_TOKENS - base_tokens_count

    # Generate procedural native text in memory
    raw_native_text = generate_native_text_block(code, prompt_id, needed_length_est=15000)
    native_tokens = tokenizer.encode(raw_native_text)

    # Initial token slice
    chunk_ids = native_tokens[:needed_chunk_tokens]
    chunk_text = tokenizer.decode(chunk_ids)

    user_prompt = f"{user_prefix}{chunk_text}"
    full_text = f"system: {system_prompt}\nuser: {user_prompt}\n"
    current_count = len(tokenizer.encode(full_text))

    # Calibration loop for EXACT 1,000 input tokens
    curr_len = needed_chunk_tokens
    while current_count < TARGET_INPUT_TOKENS:
        curr_len += 1
        chunk_ids = native_tokens[:curr_len]
        chunk_text = tokenizer.decode(chunk_ids)
        user_prompt = f"{user_prefix}{chunk_text}"
        full_text = f"system: {system_prompt}\nuser: {user_prompt}\n"
        current_count = len(tokenizer.encode(full_text))

    while current_count > TARGET_INPUT_TOKENS:
        curr_len -= 1
        chunk_ids = native_tokens[:curr_len]
        chunk_text = tokenizer.decode(chunk_ids)
        user_prompt = f"{user_prefix}{chunk_text}"
        full_text = f"system: {system_prompt}\nuser: {user_prompt}\n"
        current_count = len(tokenizer.encode(full_text))

    return {
        "payload": {
            "model": "meta-llama/Meta-Llama-3-8B-Instruct",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": 0.7,
            "max_tokens": 1000,
            "min_tokens": 1000,
            "stream": True
        }
    }

def main():
    print("Loading local Llama-3 Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct", verbose=False)

    for size in DATASET_SIZES:
        output_filename = f"multilingual_prompt_{size}.json"
        print(f"\nBuilding {output_filename} ({size} prompts offline)...")

        # Exact language counts (35% FR, 35% ES, 15% MR, 15% HI)
        counts = {lang["code"]: int(size * lang["ratio"]) for lang in LANG_CONFIG}
        counts["fra_Latn"] += size - sum(counts.values())

        lang_pool = []
        for lang in LANG_CONFIG:
            lang_pool.extend([lang] * counts[lang["code"]])

        random.seed(42)
        random.shuffle(lang_pool)

        dataset = {"data": []}

        for idx, selected_lang in enumerate(lang_pool):
            entry = calibrate_prompt_to_1000_tokens(tokenizer, selected_lang, prompt_id=idx)
            dataset["data"].append(entry)

            if (idx + 1) % 2500 == 0 or (idx + 1) == size:
                print(f"  Progress: {idx + 1}/{size} exact 1000-token native prompts generated.")

        with open(output_filename, "w", encoding="utf-8") as f:
            json.dump(dataset, f, indent=2, ensure_ascii=False)

        print(f"-> Created {output_filename} successfully.")

if __name__ == "__main__":
    main()
