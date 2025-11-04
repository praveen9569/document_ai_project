from fastapi import FastAPI, UploadFile, File
import uvicorn, os, json
from your_pipeline import extract_text, clean_text, extract_fields, make_output  # import your functions

app = FastAPI()

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Save the uploaded file temporarily
    tmp_path = "/tmp/uploaded_doc.png"
    with open(tmp_path, "wb") as f:
        f.write(await file.read())

    text = extract_text(tmp_path)
    clean = clean_text(text)
    fields = extract_fields(clean)
    result = make_output("invoice", fields, "Valid", 0.95)
    return result

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
