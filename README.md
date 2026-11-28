# SignFlow AI — Sign Language Detection & Sentence Prediction (Streamlit + VS Code)

An end-to-end AI Sign Language Detection & Sentence Prediction project combining:
- **Streamlit Frontend** (`streamlit_app.py`) — Live webcam & snapshot detection, interactive word prediction, natural English sentence builder, custom gesture training, and offline voice output (`pyttsx3`).
- **MediaPipe 21-Point Hand Tracking** (`vision/hand_tracker.py`) — Real-time hand skeleton & bounding box detection.
- **Hybrid Gesture & Word Classifier** (`vision/gesture_classifier.py`) — Zero-shot word & ASL alphabet recognition + live custom `MLPClassifier` training.
- **98-Word LSTM Motion Model Bridge** (`vision/lstm_predictor.py`) — Compatible with your `language.ipynb` workflow (`models/sign_language_model_100.keras` + `models/label_encoder.pkl`).
- **Word & Sentence Prediction Engine** (`nlp/sentence_predictor.py`) — Spelling autocomplete, context-aware next-word prediction, and sign-gloss to natural English sentence refinement across all 98+ conversational words.

## How to Run in VS Code

1. Open the folder `C:\Users\Acer\.gemini\antigravity\scratch\sign_language_studio` in **VS Code** (`File -> Open Folder...`).
2. Open the VS Code Terminal (`Ctrl + ~`) and run:
   ```powershell
   python -m streamlit run streamlit_app.py
   ```
   *(Or press `F5` in VS Code to launch **Run SignFlow AI (Streamlit)** directly from `.vscode/launch.json`.)*
3. Streamlit will open **http://localhost:8501** in your browser.
4. *(Optional)* If you already trained `sign_language_model_100.keras` and `label_encoder.pkl` from `notebooks/language.ipynb`, place both files inside the `models/` folder to enable the **98-Word LSTM Model** mode in the sidebar.
