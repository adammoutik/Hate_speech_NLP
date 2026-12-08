# Hate Speech & Toxic Comment Stream Moderation Simulator

Real-time hate speech and toxic comment moderation simulator built with **Streamlit**, powered by a hybrid ensemble combining a fine-tuned **DistilBERT** (`distilbert-base-uncased`) classifier and a **TF-IDF + Logistic Regression** model trained on `OxAISH-AL-LLM/wiki_toxic`.

## Project Structure

- `app.py` — Streamlit web application with a Live Stream Simulation dashboard and Single Message Inspector.
- `model_pipeline.py` — Shared `SocialMediaTextCleaner`, `HateSpeechStreamSimulator`, and model loading utilities.
- `train_and_save.py` — Standalone script to train and export both models into `models/`.
- `Hate_speech_Adam_Moutik_SDIA(1).ipynb` — Full EDA, preprocessing, model training, evaluation, and simulation notebook.
- `requirements.txt` — Python dependencies.

## Setup & Usage

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Prepare trained models in `models/`**
   - **Option A (Train locally):**
     ```bash
     python train_and_save.py
     ```
     For a fast (~10s) TF-IDF + Logistic Regression baseline only:
     ```bash
     python train_and_save.py --tfidf-only
     ```
   - **Option B (Export from Google Colab):** Run the export cell in the notebook and extract `models.zip` into the project root so `models/` contains `distilbert/` and `tfidf_lr.joblib`.

3. **Run the Streamlit app**
   ```bash
   streamlit run app.py
   ```

## Moderation Tiers

By default, the simulator scores each message as `0.75 * P(DistilBERT) + 0.25 * P(TF-IDF LogReg)` and routes it into:
- **NORMAL** (`p < 0.40`) → `ALLOW`
- **OFFENSANT (Borderline)** (`0.40 <= p < 0.75`) → `HUMAN-REVIEW`
- **HAINEUX (Severe)** (`p >= 0.75`) → `AUTO-BLOCK`
