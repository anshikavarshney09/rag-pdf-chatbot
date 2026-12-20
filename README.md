# Chat with your PDF (RAG Chatbot)

A Retrieval-Augmented Generation (RAG) app that lets you upload a PDF and ask questions about it. Answers are generated only from the document's content and include page references, so you can check them against the source.

**Live demo:**https://rag-pdf-chatbot-personal.streamlit.app/

Screenshot:<img width="1066" height="850" alt="rag_projectss" src="https://github.com/user-attachments/assets/d4cb07dc-7c33-4404-bcba-77159185946c" />



## Features

- Upload any text-based PDF and chat with it
- Answers grounded in the document, with page numbers
- "Sources" panel under each answer showing the retrieved passages
- Says it couldn't find the answer when the document doesn't contain it
- Index is cached, so asking follow-up questions on the same PDF is fast

## How it works

1. The PDF is loaded page by page with `PyPDFLoader`.
2. Text is split into overlapping chunks (800 characters, 120 overlap) using `RecursiveCharacterTextSplitter`.
3. Each chunk is embedded with Google's `gemini-embedding-001` model and stored in a FAISS vector index.
4. For each question, the 4 most similar chunks are retrieved.
5. The chunks and the question go to `gemini-2.5-flash` with an instruction to answer only from the context and cite pages.

## Tech stack

Python, Streamlit, LangChain, FAISS, Google Gemini (embeddings and chat model), PyPDF

## Run locally

```bash
git clone https://github.com/<anshikavarshney09>/rag-pdf-chatbot.git
cd rag-pdf-chatbot

python -m venv venv
# Windows: venv\Scripts\activate
# macOS/Linux: source venv/bin/activate

pip install -r requirements.txt
```

Create a `.env` file in the project folder:

```
GOOGLE_API_KEY=your_api_key_here
```

You can get a key from [Google AI Studio](https://aistudio.google.com/). Then start the app:

```bash
python -m streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (the `.env` file is ignored and will not be uploaded).
2. Create a new app at [share.streamlit.io](https://share.streamlit.io) and select this repository with `app.py` as the main file.
3. In the app's **Settings > Secrets**, add:

```
GOOGLE_API_KEY = "your_api_key_here"
```

## Limitations

- Works best with text-based PDFs. Scanned PDFs need OCR first.
- The chat history is shown on screen but is not sent to the model, so follow-up questions that depend on earlier answers may not work.
- The index lives in memory and is rebuilt when the app restarts.

## Possible improvements

- Pass recent chat history to the model for follow-up questions
- Support multiple PDFs at once
- Add OCR for scanned documents
- Save the vector index to disk

## Author

Anshika Varshney
