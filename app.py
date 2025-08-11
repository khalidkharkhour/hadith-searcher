import streamlit as st
import requests
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer, util
import numpy as np
from urllib.parse import quote
from langdetect import detect

# Configuration
st.title("Recherche Multilingue de Hadiths Similaires")
st.write("Entrez un hadith ou une requête (en arabe, français, anglais, etc.) pour trouver des hadiths similaires sur le web.")

# Modèle pour les embeddings sémantiques (multilingue)
@st.cache_resource
def load_model():
    return SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')

model = load_model()

# Fonction pour détecter la langue
def detect_language(text):
    try:
        return detect(text)
    except:
        return "en"  # Par défaut, anglais

# Fonction pour faire une recherche Google personnalisée
def search_web(query, num_results=10):
    # Adapter la recherche selon la langue détectée
    lang = detect_language(query)
    if lang == "ar":
        search_query = f"{quote(query)} hadith site:sunnah.com | site:hadith.com | site:islamweb.net"
    else:
        search_query = f"{quote(query)} hadith site:sunnah.com | site:hadithapi.pages.dev | site:hadith.com"
    
    search_url = f"https://www.google.com/search?q={search_query}"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
        "Accept-Language": f"{lang},en;q=0.9"
    }
    try:
        response = requests.get(search_url, headers=headers)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        results = []
        for g in soup.find_all('div', class_='g')[:num_results]:
            title = g.find('h3')
            snippet = g.find('div', class_='VwiC3b')
            if title and snippet:
                results.append({
                    'title': title.text,
                    'snippet': snippet.text,
                    'link': g.find('a')['href']
                })
        return results
    except Exception as e:
        st.error(f"Erreur lors de la recherche web : {e}")
        return []

# Fonction pour extraire le texte des hadiths depuis une URL
def extract_hadith_text(url):
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        # Extraction améliorée pour gérer les contenus en arabe
        text_elements = soup.find_all(['p', 'div', 'span'], class_=['hadithText', 'text', 'arabic'])
        text = ' '.join(element.get_text(strip=True) for element in text_elements if element.get_text(strip=True))
        if not text:
            text = ' '.join(p.get_text(strip=True) for p in soup.find_all('p'))
        return text
    except Exception as e:
        st.warning(f"Impossible d'extraire le texte de {url}: {e}")
        return ""

# Interface utilisateur
query = st.text_area("Entrez votre requête ou texte de hadith (arabe, français, anglais, etc.)", height=100)
if st.button("Rechercher"):
    if query.strip():
        with st.spinner("Recherche en cours..."):
            # Recherche sur le web
            results = search_web(query)
            
            # Extraction et encodage des textes
            hadiths = []
            for result in results:
                text = extract_hadith_text(result['link'])
                if text:
                    hadiths.append({
                        'text': text,
                        'title': result['title'],
                        'link': result['link']
                    })
            
            if not hadiths:
                st.warning("Aucun hadith trouvé. Essayez une autre requête ou vérifiez votre connexion.")
            else:
                # Encoder la requête et les hadiths
                query_embedding = model.encode(query, convert_to_tensor=True)
                hadith_embeddings = model.encode([h['text'] for h in hadiths], convert_to_tensor=True)
                
                # Calculer les similarités
                similarities = util.cos_sim(query_embedding, hadith_embeddings)[0]
                
                # Trier les résultats par similarité
                sorted_results = sorted(
                    zip(similarities, hadiths),
                    key=lambda x: x[0],
                    reverse=True
                )
                
                # Afficher les résultats
                st.subheader("Hadiths similaires trouvés :")
                for sim, hadith in sorted_results[:5]:
                    st.write(f"**Similarité :** {sim:.2f}")
                    st.write(f"**Titre :** {hadith['title']}")
                    st.write(f"**Extrait :** {hadith['text'][:200]}...")
                    st.write(f"**Lien :** {hadith['link']}")
                    st.write("---")
    else:
        st.error("Veuillez entrer une requête valide.")
