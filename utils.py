import os
import re
import streamlit as st

UPLOAD_DIR = "uploaded_documents"

def save_uploaded_files(uploaded_files):
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    paths = []
    for file in uploaded_files:
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", file.name)
        path = os.path.join(UPLOAD_DIR, safe_name)
        with open(path, "wb") as f:
            f.write(file.getbuffer())
        paths.append(path)
    return paths
