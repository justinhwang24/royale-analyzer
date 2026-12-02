import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import uvicorn
from rfa.main import get_app
if __name__ == "__main__":
    uvicorn.run(get_app(), host="127.0.0.1", port=8000)
