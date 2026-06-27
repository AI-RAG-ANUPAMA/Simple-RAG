
## Setup & Reproducible Run Steps (Windows PowerShell)

This file documents a minimal, reproducible way to set up and run the project on Windows using PowerShell and Python 3.11. It includes virtual environment setup, dependency installation, environment variable guidance, how to run the demo scripts and the Streamlit UI, and how to run the tests.

### Prerequisites
- Windows (tested with PowerShell)
- Python 3.11 installed and on PATH (recommended)
- Git (to clone repository)

Verify Python is available in PowerShell:

```powershell
python --version
pip --version
```

### Clone repository

```powershell
git clone <your-repo-url> repo
cd repo
```

Replace `<your-repo-url>` with your repository URL and `repo` with the local folder name you want.

### Create and activate a virtual environment (PowerShell)

```powershell
python -m venv .venv
# Activate the venv (PowerShell)
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If your PowerShell blocks script execution, you can relax the policy temporarily (run as Administrator):

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
```

### Install Python dependencies

From the project root (where `requirements.txt` is located):

```powershell
pip install -r requirements.txt
```

Notes:
- `faiss-cpu` can sometimes be difficult to install on Windows via pip. If you run into problems, try one of these options:
  - Use conda/Miniconda: `conda install -c conda-forge faiss-cpu`
  - Use Windows Subsystem for Linux (WSL) and install there
  - If pip fails, check the error and consider installing a matching `faiss-cpu` wheel for your Python version

### Environment variables (.env)

The project reads API keys from environment variables. Create a `.env` file in the project root with keys you need. Example `.env`:

```
OPENAI_API_KEY=sk-...
GROQ_API_KEY=your_groq_key_here
COHERE_API_KEY=your_cohere_key_here
# Any other provider keys you need
```

PowerShell one-off (temporary) environment variables:

```powershell
$env:OPENAI_API_KEY = 'sk-...'
$env:GROQ_API_KEY = '...'
```

Note: The project uses `python-dotenv` to load `.env` automatically in many scripts.

### Running the project (examples)

1) Quick script (entrypoint used for debugging):

```powershell
# From project root
python main.py
```

2) Full pipeline runner (this script expects to be run from the repository root; it may rely on files in `code/src/data`):

```powershell
# Ensure the code package is discoverable by Python (adds `code` to PYTHONPATH)
$env:PYTHONPATH = "code"
# Then run
python code/src/rag-appmain.py
```

If you prefer, you can run from the `code/src` folder to keep imports simple:

```powershell
Push-Location code\src
python rag-appmain.py
Pop-Location
```

3) Streamlit UI (interactive)

```powershell
# Activate venv first
streamlit run code/src/ui/app.py
```

This will open a local web UI where you can upload a CSV of questions and run the pipeline interactively.

### Running tests

The unit tests are in `code/tests`. Tests expect `src` to be importable as a top-level package. Ensure `code` is on `PYTHONPATH` when running the tests.

PowerShell command to run tests:

```powershell
# From project root
$env:PYTHONPATH = "code"
python -m unittest discover -s code/tests -p "test_*.py"
```

Or run a single test file:

```powershell
$env:PYTHONPATH = "code"
python -m unittest code.tests.test_rag_pipeline
```

Expected outcome: The `TestRAGPipeline` should run (tests use a mock retriever to avoid real API calls).

### Troubleshooting
- ImportError: If Python cannot import `src` modules, confirm `$env:PYTHONPATH = "code"` is set before running the script or tests.
- faiss installation errors: try conda or WSL as noted above.
- API errors: make sure relevant keys are present in `.env` or in PowerShell environment variables.

### Notes & tips
- The pipeline may call external LLM/embedding providers (OpenAI, Cohere, Groq). To avoid costs during development, prefer to use mocks or run the unit tests which use a MockRetriever.
- If you intend to run large embeddings locally, ensure you have enough RAM and the right FAISS index type. For small demos, `hnsw` or `flat` indexes are fine.

### Quick checklist

- [ ] Install Python 3.11
- [ ] Create and activate virtual environment
- [ ] pip install -r requirements.txt
- [ ] Create `.env` with required API keys
- [ ] Run `streamlit run code/src/ui/app.py` for UI
- [ ] Run unit tests: `$env:PYTHONPATH = "code"; python -m unittest discover -s code/tests -p "test_*.py"`

# Allow the activation script to run in this session only:
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# Then activate the venv
.\.venv\Scripts\Activate.ps1

---

