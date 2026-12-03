from sentence_transformers import SentenceTransformer

model =SentenceTransformer('all-MiniLM-L6-v2',local_files_only=True)

def embed_text(text:str):
    return model.encode(text)
