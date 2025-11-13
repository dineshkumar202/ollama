import gradio as gr
import ollama
from PyPDF2 import PdfReader
from docx import Document

model_name = "qwen2.5:0.5b"

def generate(file, userinput):
    t = ""

    # If a file is uploaded, read its content
    if file is not None:
        filename = file.name.lower()
        
        if filename.endswith(".pdf"):
            # Optionally, you can read only first few pages to avoid huge prompts
            t = "\n".join(p.extract_text() or "" for p in PdfReader(file).pages[:5])
        elif filename.endswith(".docx"):
            t = "\n".join(p.text or "" for p in Document(file).paragraphs)
        elif filename.endswith(".txt") or filename.endswith(".csv"):
            with open(file.name, "r", encoding="utf-8") as f:
                t = f.read()
        else:
            return "Unsupported file type."

    # Construct prompt with instruction for detailed response
    if t:
        prompt = f"""
You are an intelligent assistant.
Use the data from the uploaded file to answer the user's question.
Provide a detailed and comprehensive response.

File content:
{t}

User question:
{userinput}
"""
    else:
        prompt = f"""
You are an intelligent assistant.
Answer the user's question using general knowledge.
Provide a detailed and comprehensive response.

User question:
{userinput}
"""

    # Get response from Ollama
    response = ollama.chat(
        model=model_name,
        messages=[{"role": "user", "content": prompt}]
    )
    
    return response["message"]["content"]

# Gradio Interface
gr.Interface(
    fn=generate,
    inputs=[
        gr.File(label="Upload a PDF, DOCX, TXT, or CSV file (optional)"),
        gr.Textbox(label="Enter your query")
    ],
    outputs=gr.Textbox(label="Generated recommendation", lines=20),
    title="AI File Assistant"
).launch(share=True, inline=True)