# ResearchLens AI
Multi-PDF research assistant using LangChain, FAISS, MiniLM, Groq and Streamlit.

## Local setup (Python 3.11 recommended)
Install `pip install -r requirements.txt`. Copy `.env.example` to `.env` and set your Groq key, or enter it in the app. Run `python -m streamlit run app.py`.
For the notebook, create `research_papers/` and add text-based PDFs. Run cells in order.

## Streamlit Community Cloud
Upload app.py and requirements.txt to GitHub. Create an app at https://share.streamlit.io and select app.py. Enter the API key in the app sidebar. Do not commit API keys.

## Limitations
Text PDFs only; no OCR or reliable figure/table extraction. Answers use retrieved excerpts rather than full papers. Chat history is displayed but not used for follow-up resolution. Retrieved text is sent to Groq. Indexes are session-local. Use a few papers at a time to avoid API context/rate limits. Verify citations manually. Model availability can change. No end-to-end API test has been performed.
