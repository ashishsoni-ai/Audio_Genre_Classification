# import os
# import streamlit as st
# import tensorflow as tf
# import numpy as np
# import librosa

# # -------------------------------
# # Environment setup for TensorFlow
# # -------------------------------
# os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
# os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'

# # -------------------------------
# # Function: Load SavedModel
# # -------------------------------
# @st.cache_resource
# def load_model():
#     model_path = "Trained_model_best_colab_tf"  # SavedModel folder
#     model = tf.saved_model.load(model_path)
#     infer = model.signatures["serving_default"]
#     return infer

# # -------------------------------
# # Function: Load and preprocess audio data
# # -------------------------------
# def load_and_preprocess_data(file_path, target_shape=(210, 210)):
#     data = []
#     audio_data, sample_rate = librosa.load(file_path, sr=None)

#     # Chunk parameters
#     chunk_duration = 4  # seconds
#     overlap_duration = 2  # seconds
#     chunk_samples = chunk_duration * sample_rate
#     overlap_samples = overlap_duration * sample_rate
#     num_chunks = int(np.ceil((len(audio_data) - chunk_samples) / (chunk_samples - overlap_samples))) + 1

#     for i in range(num_chunks):
#         start = int(i * (chunk_samples - overlap_samples))
#         end = int(start + chunk_samples)
#         chunk = audio_data[start:end]

#         # If chunk is smaller than expected, pad it
#         if len(chunk) < chunk_samples:
#             chunk = np.pad(chunk, (0, int(chunk_samples - len(chunk))))

#         # Compute Mel spectrogram
#         mel_spectrogram = librosa.feature.melspectrogram(y=chunk, sr=sample_rate)
#         mel_spectrogram = librosa.power_to_db(mel_spectrogram, ref=np.max)
#         mel_spectrogram = (mel_spectrogram - np.mean(mel_spectrogram)) / np.std(mel_spectrogram)

#         # Add channel dimension for CNN
#         mel_spectrogram = np.expand_dims(mel_spectrogram, axis=-1)

#         # Convert to tensor and resize
#         mel_spectrogram = tf.convert_to_tensor(mel_spectrogram, dtype=tf.float32)
#         mel_spectrogram = tf.image.resize(mel_spectrogram, target_shape)

#         # Normalize to 0-1
#         mel_spectrogram = mel_spectrogram / tf.reduce_max(mel_spectrogram)

#         data.append(mel_spectrogram.numpy())

#     return np.array(data)

# # -------------------------------
# # Function: Model Prediction
# # -------------------------------
# def model_prediction(X_test):
#     infer = load_model()
#     predicted_categories = []

#     for x in X_test:
#         x = tf.expand_dims(x, axis=0)  # Add batch dimension
#         predictions = infer(tf.constant(x))
#         probs = list(predictions.values())[0].numpy()
#         predicted_categories.append(np.argmax(probs, axis=1)[0])

#     # Majority voting for multiple chunks
#     unique_elements, counts = np.unique(predicted_categories, return_counts=True)
#     max_count = np.max(counts)
#     max_elements = unique_elements[counts == max_count]
#     return max_elements[0]

# # -------------------------------
# # Streamlit UI
# # -------------------------------
# st.sidebar.title("Dashboard")
# app_mode = st.sidebar.selectbox("Select Page", ["Home", "About Project", "Prediction"])

# # -------------------------------
# # Home Page
# # -------------------------------
# if app_mode == "Home":
#     st.markdown(
#         """
#         <style>
#         .stApp {
#             background-color: #181646;
#             color: white;
#         }
#         h2, h3 {
#             color: white;
#         }
#         </style>
#         """,
#         unsafe_allow_html=True
#     )
#     st.markdown('## Welcome to the Music Genre Classification System! 🎶🎧')
#     image_path = "music_genre_home1.png"
#     if os.path.exists(image_path):
#         st.image(image_path, use_container_width=True)
#     st.markdown(""" 
# **Upload an audio file, and our system will detect its genre.**
# """)

# # -------------------------------
# # About Project Page
# # -------------------------------
# elif app_mode == "About Project":
#     st.markdown("""
# ### About Project
# Music experts have long tried to understand sound and what differentiates one song from another.

# ### About Dataset
# - 10 genres × 100 audio files each (30 seconds long, GTZAN dataset)
# - Genres: blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock
# - Mel Spectrogram images as model input
# - 2 CSV files: features extracted from audio files (full 30s and split 3s chunks)
# """)

# # -------------------------------
# # Prediction Page
# # -------------------------------
# elif app_mode == "Prediction":
#     st.header("Model Prediction")
#     test_mp3 = st.file_uploader("Upload an audio file", type=["mp3", "wav"])

#     filepath = None
#     if test_mp3 is not None:
#         os.makedirs("Test_Music", exist_ok=True)
#         filepath = os.path.join("Test_Music", test_mp3.name)
#         with open(filepath, "wb") as f:
#             f.write(test_mp3.getbuffer())

#     # Play Button
#     if st.button("Play Audio") and test_mp3 is not None:
#         st.audio(test_mp3)

#     # Predict Button
#     if st.button("Predict") and filepath is not None:
#         with st.spinner("Processing and predicting..."):
#             X_test = load_and_preprocess_data(filepath)
#             result_index = model_prediction(X_test)
#             st.balloons()
#             label = ['blues', 'classical','country','disco','hiphop','jazz','metal','pop','reggae','rock']
#             st.markdown(f"**Model Prediction:** It's a :red[{label[result_index]}] music")





import os
import streamlit as st
import tensorflow as tf
import numpy as np
import librosa

# -------------------------------
# Environment setup for TensorFlow
# -------------------------------
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'

# -------------------------------
# Load Model
# -------------------------------
@st.cache_resource
def load_model():
    model_path = "Trained_model_best_colab_tf"  # SavedModel folder
    model = tf.saved_model.load(model_path)
    infer = model.signatures["serving_default"]
    return infer

# -------------------------------
# Load and Preprocess Audio
# -------------------------------
def load_and_preprocess_data(file_path, target_shape=(210, 210)):
    data = []
    audio_data, sample_rate = librosa.load(file_path, sr=None)
    chunk_duration, overlap_duration = 4, 2
    chunk_samples = chunk_duration * sample_rate
    overlap_samples = overlap_duration * sample_rate
    num_chunks = int(np.ceil((len(audio_data) - chunk_samples) / (chunk_samples - overlap_samples))) + 1

    for i in range(num_chunks):
        start = int(i * (chunk_samples - overlap_samples))
        end = int(start + chunk_samples)
        chunk = audio_data[start:end]
        if len(chunk) < chunk_samples:
            chunk = np.pad(chunk, (0, int(chunk_samples - len(chunk))))

        mel_spec = librosa.feature.melspectrogram(y=chunk, sr=sample_rate)
        mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
        mel_spec = (mel_spec - np.mean(mel_spec)) / np.std(mel_spec)
        mel_spec = np.expand_dims(mel_spec, axis=-1)
        mel_spec = tf.image.resize(tf.convert_to_tensor(mel_spec, dtype=tf.float32), target_shape)
        mel_spec = mel_spec / tf.reduce_max(mel_spec)
        data.append(mel_spec.numpy())

    return np.array(data)

# -------------------------------
# Prediction
# -------------------------------
def model_prediction(X_test):
    infer = load_model()
    predicted_categories = []

    for x in X_test:
        x = tf.expand_dims(x, axis=0)
        predictions = infer(tf.constant(x))
        probs = list(predictions.values())[0].numpy()
        predicted_categories.append(np.argmax(probs, axis=1)[0])

    unique_elements, counts = np.unique(predicted_categories, return_counts=True)
    max_elements = unique_elements[counts == np.max(counts)]
    return max_elements[0]

# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(
    page_title="Music Genre Classifier",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Sidebar
st.sidebar.markdown("# 🎶 Music Genre Classifier")
app_mode = st.sidebar.radio("Navigation", ["Home", "About Project", "Prediction"])

# -------------------------------
# Home Page
# -------------------------------
if app_mode == "Home":
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #0f111a;
            color: white;
        }
        h1, h2, h3 {
            color: #f5b700;
        }
        .stButton button {
            background-color: #f5b700;
            color: black;
            font-weight: bold;
        }
        </style>
        """, unsafe_allow_html=True
    )

    st.markdown("<h1 style='text-align:center'>🎵 Music Genre Classification 🎵</h1>", unsafe_allow_html=True)
    st.markdown("<h3 style='text-align:center'>Upload your audio and discover its genre!</h3>", unsafe_allow_html=True)

    col1, col2 = st.columns([2, 3])
    with col1:
        image_path = "music_genre_home1.png"
        if os.path.exists(image_path):
            st.image(image_path, use_container_width=True)
    with col2:
        st.markdown("""
        #### How it Works:
        1. Upload a music file (.mp3 or .wav)
        2. The system splits it into chunks
        3. Converts chunks into Mel Spectrograms
        4. Predicts the genre using a trained CNN model
        """)
        st.markdown("**Genres Supported:** Blues, Classical, Country, Disco, HipHop, Jazz, Metal, Pop, Reggae, Rock")

# -------------------------------
# About Project Page
# -------------------------------
elif app_mode == "About Project":
    st.markdown("<h2>About Project</h2>", unsafe_allow_html=True)
    st.markdown("""
    Music experts have long tried to understand sound and what differentiates one song from another.

    **Dataset Used (GTZAN):**
    - 10 genres × 100 audio files each (30 seconds long)
    - Genres: blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock
    - Mel Spectrogram images as model input
    - 2 CSV files: features extracted from full 30s audio and 3s chunks

    **Model:** CNN trained on Mel Spectrograms of audio chunks
    """)

# -------------------------------
# Prediction Page
# -------------------------------
elif app_mode == "Prediction":
    st.markdown("<h2>Predict Music Genre 🎧</h2>", unsafe_allow_html=True)
    test_mp3 = st.file_uploader("Upload an audio file", type=["mp3", "wav"])

    filepath = None
    if test_mp3 is not None:
        os.makedirs("Test_Music", exist_ok=True)
        filepath = os.path.join("Test_Music", test_mp3.name)
        with open(filepath, "wb") as f:
            f.write(test_mp3.getbuffer())

    col1, col2 = st.columns([1, 2])
    with col1:
        if st.button("Play Audio") and test_mp3 is not None:
            st.audio(test_mp3)

    with col2:
        if st.button("Predict") and filepath is not None:
            with st.spinner("Processing audio and predicting..."):
                X_test = load_and_preprocess_data(filepath)
                result_index = model_prediction(X_test)
                genres = ['blues', 'classical','country','disco','hiphop','jazz','metal','pop','reggae','rock']
                st.success(f"**Predicted Genre:** 🎶 {genres[result_index]}")
                st.balloons()

