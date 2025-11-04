import streamlit as st
import json
import os
import torch
import easyocr
import spacy
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
from PIL import Image
import tempfile
import re
import numpy as np

# ---------- STREAMLIT PAGE CONFIG ----------
st.set_page_config(page_title="Document AI System", layout="wide")
st.title("📄 Multi-Document AI System")
st.markdown("Upload any **Invoice**, **Resume**, or **Report** — and the AI will analyze, extract info, and interpret results.")

# ---------- LOAD MODELS ----------
reader = easyocr.Reader(['en'])
nlp = spacy.load("en_core_web_sm")
ner_pipeline = pipeline("ner", model="dslim/bert-base-NER", grouped_entities=True)

# Load classification model (pre-trained BERT for now)
model_path = "./models"
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# ---------- HELPER FUNCTIONS ----------
def extract_text(image_path):
    """Use OCR to extract text from image."""
    result = reader.readtext(image_path, detail=0)
    return " ".join(result)

def extract_fields(text):
    """Extract key information like amounts or invoice numbers."""
    entities = ner_pipeline(text)
    amounts = re.findall(r'[₹$]\s?\d+[,.\d]*', text)
    invoice_numbers = re.findall(r'(?:INV|Invoice)\s?[-:]?\s?\d+', text)
    return {"entities": entities, "amounts": amounts, "invoice_numbers": invoice_numbers}

def classify_document(text):
    """Predict whether document is invoice, resume, or report."""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    labels = ["invoice", "resume", "report"]
    return dict(zip(labels, probs))

def convert_to_serializable(obj):
    """Convert non-serializable NumPy/Tensor objects to Python types."""
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(v) for v in obj]
    else:
        return obj

# ---------- STREAMLIT INTERFACE ----------
uploaded_file = st.file_uploader("📂 Upload a document image", type=["jpg", "jpeg", "png", "pdf"])

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False) as temp_file:
        temp_file.write(uploaded_file.read())
        image_path = temp_file.name

    st.image(Image.open(image_path), caption="Uploaded Document", use_container_width=True)

    if st.button("🔍 Analyze Document"):
        with st.spinner("Processing... Please wait."):
            text = extract_text(image_path)
            fields = extract_fields(text)
            probs = classify_document(text)

            doc_type = max(probs, key=probs.get)
            confidence = probs[doc_type]

            result = {
                "document_type": doc_type,
                "fields_extracted": fields,
                "decision": "Valid" if confidence > 0.5 else "Incomplete",
                "confidence_score": round(float(confidence), 2)
            }

            # Display results
            st.subheader("🧾 Extracted Text")
            st.write(text)

            st.subheader("📊 Extracted Information")
            st.json(result)

            st.subheader("📈 Confidence Scores")
            st.bar_chart(probs)

            # Save JSON output
            output_dir = "./results/outputs"
            os.makedirs(output_dir, exist_ok=True)

            result = convert_to_serializable(result)

            with open(os.path.join(output_dir, "streamlit_output.json"), "w") as f:
                json.dump(result, f, indent=4)

            st.success("✅ Analysis complete! JSON saved in `results/outputs/streamlit_output.json`.")
