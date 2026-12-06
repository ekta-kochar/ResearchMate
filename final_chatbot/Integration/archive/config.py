"""All configurable settings for this standalone Integration application."""
from __future__ import annotations
import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / '.env')
DB_PATH = ROOT / 'chroma_db'
MODEL_NAME = os.getenv('EMBEDDING_MODEL', 'sentence-transformers/all-MiniLM-L6-v2')
COLLECTION = 'researchmate_papers_v1'
GROQ_MODEL = os.getenv('GROQ_MODEL', 'openai/gpt-oss-20b')
GROQ_API_KEY = os.getenv('GROQ_API_KEY', '')
NCBI_EMAIL = os.getenv('NCBI_EMAIL', '')
NCBI_API_KEY = os.getenv('NCBI_API_KEY', '')
SEMANTIC_THRESHOLD = float(os.getenv('SEMANTIC_THRESHOLD', '0.65'))
MIN_RELEVANT_PAPERS = int(os.getenv('MIN_RELEVANT_PAPERS', '2'))
MAX_PUBMED_RESULTS = int(os.getenv('MAX_PUBMED_RESULTS', '20'))
