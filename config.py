import os
from dotenv import load_dotenv

load_dotenv()

GDRIVE_CREDENTIALS_PATH = os.getenv("GDRIVE_CREDENTIALS_PATH", "credentials.json")
GDRIVE_OAUTH_CLIENT_PATH = os.getenv("GDRIVE_OAUTH_CLIENT_PATH", "oauth_credentials.json")
GDRIVE_TOKEN_PATH = os.getenv("GDRIVE_TOKEN_PATH", "token.json")
GDRIVE_FOLDER_ID = os.getenv("GDRIVE_FOLDER_ID", "")

DATA_DIR = os.getenv("DATA_DIR", "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
SYNC_STATE_PATH = os.path.join(DATA_DIR, "sync_state.json")

EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "180"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "35"))
TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SIM = float(os.getenv("MIN_SIM", "0.35"))

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")
