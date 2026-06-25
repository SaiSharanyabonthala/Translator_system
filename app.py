import streamlit as st
import io

# --- STEP 1: SET PAGE CONFIG & EXECUTIVE THEME ---
st.set_page_config(
    page_title="Translation System",
    page_icon="🤖",
    layout="centered"
)

# Custom Theme Styling
st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg, #030914 0%, #0A192F 100%);
        color: #F4F6F9;
        font-family: 'Inter', 'Helvetica Neue', sans-serif;
    }
    
    .main-title {
        color: transparent;
        background: linear-gradient(90deg, #E6C687 0%, #C5A059 50%, #9A7B43 100%);
        -webkit-background-clip: text;
        background-clip: text;
        font-size: 2.8rem !important;
        font-weight: 800 !important;
        text-align: center;
        letter-spacing: -0.03em;
        margin-bottom: 5px;
        text-transform: uppercase;
    }
    
    .subtitle {
        color: #8892B0;
        text-align: center;
        font-size: 1rem;
        font-weight: 400;
        letter-spacing: 0.05em;
        margin-bottom: 35px;
        text-transform: uppercase;
    }
    
    label {
        color: #C5A059 !important;
        font-weight: 600 !important;
        letter-spacing: 0.03em;
        text-transform: uppercase;
        font-size: 0.85rem !important;
        margin-bottom: 8px !important;
    }
    
    div[data-baseweb="select"], div[data-baseweb="textarea"] {
        background-color: rgba(10, 25, 47, 0.7) !important;
        border: 1px solid rgba(197, 160, 89, 0.2) !important;
        border-radius: 12px !important;
        backdrop-filter: blur(10px);
        transition: all 0.4s cubic-bezier(0.16, 1, 0.3, 1) !important;
    }
    
    div[data-baseweb="select"]:focus-within, div[data-baseweb="textarea"]:focus-within {
        border-color: #C5A059 !important;
        box-shadow: 0 0 15px rgba(197, 160, 89, 0.15) !important;
    }
    
    textarea {
        color: #F4F6F9 !important;
        font-size: 1.05rem !important;
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #E6C687 0%, #C5A059 100%) !important;
        color: #030914 !important;
        font-weight: 700 !important;
        font-size: 16px !important;
        letter-spacing: 0.05em !important;
        text-transform: uppercase !important;
        border-radius: 8px !important;
        border: 1px solid #E6C687 !important;
        padding: 14px 20px !important;
        width: 100%;
        margin-top: 15px;
        transition: all 0.3s cubic-bezier(0.16, 1, 0.3, 1) !important;
        box-shadow: 0 4px 20px rgba(197, 160, 89, 0.2);
    }
    
    .stButton > button:hover {
        background: linear-gradient(135deg, #C5A059 0%, #9A7B43 100%) !important;
        transform: translateY(-2px);
        box-shadow: 0 6px 25px rgba(197, 160, 89, 0.35);
        color: #FFFFFF !important;
    }
    
    .stAlert {
        background-color: rgba(197, 160, 89, 0.05) !important;
        border: 1px solid rgba(197, 160, 89, 0.3) !important;
        border-radius: 12px !important;
        color: #F4F6F9 !important;
        padding: 20px !important;
    }
    
    .output-box {
        background: rgba(255, 255, 255, 0.02);
        border-left: 3px solid #C5A059;
        padding: 18px;
        border-radius: 4px 12px 12px 4px;
        font-size: 1.15rem;
        line-height: 1.6;
        color: #F4F6F9;
        margin-top: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# --- STEP 2: INITIALIZE STATE LOGS SAFELY ---
if "translation_history" not in st.session_state:
    st.session_state.translation_history = []
if "last_translation" not in st.session_state:
    st.session_state.last_translation = ""

# --- STEP 3: UI ELEMENTS ---
st.markdown("<p class='main-title'>Translation System</p>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Neural Machine Translation Systems</p>", unsafe_allow_html=True)

target_lang = st.selectbox(
    "Select Target Dialect:",
    ["French", "Spanish", "German", "Hindi", "Japanese"]
)

lang_codes = {
    "French": "fra_Latn", "Spanish": "spa_Latn", "German": "deu_Latn",
    "Hindi": "hin_Deva", "Japanese": "jpn_Jpan"
}
tts_langs = {
    "French": "fr", "Spanish": "es", "German": "de",
    "Hindi": "hi", "Japanese": "ja"
}

user_text = st.text_area("Source Text (English):", "   ")

# --- STEP 4: LAZY LOADING FUNCTION ---
@st.cache_resource
def load_translation_model():
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    model_name = "facebook/nllb-200-distilled-600M"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model

# --- STEP 5: TRANSLATION TRIGGER ---
if st.button("Translate"):
    if user_text.strip() == "" or user_text == "   ":
        st.warning("Please enter valid text to translate.")
    else:
        status_text = st.info("🔄 Synchronizing...")
        tokenizer, model = load_translation_model()
        status_text.empty()
        
        with st.spinner("Decoding core embeddings..."):
            inputs = tokenizer(user_text, return_tensors="pt")
            target_lang_code = lang_codes[target_lang]
            forced_bos_token_id = tokenizer.convert_tokens_to_ids(target_lang_code)
            
            translated_tokens = model.generate(
                **inputs, 
                forced_bos_token_id=forced_bos_token_id, 
                max_length=128
            )
            
            # Enforce clean string decoding explicitly
            translated_text = tokenizer.decode(translated_tokens, skip_special_tokens=True)
            st.session_state.last_translation = str(translated_text)
            
            st.session_state.translation_history.insert(0, {
                "source": user_text,
                "translated": str(translated_text),
                "lang": target_lang
            })
            st.session_state.translation_history = st.session_state.translation_history[:5]

# --- STEP 6: OUTPUT & UTILITY GRIDS ---
if st.session_state.last_translation:
    st.markdown("<h3 style='color: #C5A059; font-size: 1rem; letter-spacing:0.05em; text-transform:uppercase; margin-top:30px; margin-bottom:5px;'>Output System Matrix:</h3>", unsafe_allow_html=True)
    st.markdown(f"<div class='output-box'>{st.session_state.last_translation}</div>", unsafe_allow_html=True)
    
    util_col1, util_col2 = st.columns(2)
    
    with util_col1:
        st.write("")
        try:
            from gtts import gTTS
            tts = gTTS(text=str(st.session_state.last_translation), lang=tts_langs[target_lang])
            fp = io.BytesIO()
            tts.write_to_fp(fp)
            st.audio(fp, format="audio/mp3")
        except Exception as e:
            st.error("Audio Engine Engine Unavailable. Run: pip install gTTS")
            
    with util_col2:
        st.write("")
        # Clean string casting to prevent list attribute manipulation errors
        clean_text = str(st.session_state.last_translation).replace("`", "\\`").replace("\n", "\\n")
        copy_html = f"""
        <button onclick="navigator.clipboard.writeText(`{clean_text}`)" 
        style="width:100%; background:transparent; color:#C5A059; border:1px solid #C5A059; padding:12px; border-radius:8px; font-weight:bold; cursor:pointer; margin-top:12px; font-size:14px; letter-spacing:0.05em; text-transform:uppercase;">
        📋 Copy To Clipboard
        </button>
        """
        st.components.v1.html(copy_html, height=70)

# --- STEP 7: HISTORICAL TRANSLATION LOGS ---
if st.session_state.translation_history:
    st.write("---")
    st.markdown("<h3 style='color: #8892B0; font-size: 1rem; letter-spacing:0.05em; text-transform:uppercase; margin-top:10px;'>Recent System Logs</h3>", unsafe_allow_html=True)
    
    for idx, log in enumerate(st.session_state.translation_history):
        with st.expander(f"📋 Log #{idx+1}: English ➔ {log['lang']} ({log['source'][:20]}...)"):
            st.markdown(f"**Source Text:** {log['source']}")
            st.markdown(f"**Translation Matrix:** {log['translated']}")