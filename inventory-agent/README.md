# Inventory Agent

## Streamlit frontend

The Streamlit app communicates with the existing FastAPI service; it does not
access the SQLite database directly. Run the backend and frontend from the
project root in separate terminals:

```powershell
python -m pip install -r requirements.txt
python -m pip install streamlit requests
python -m uvicorn app.main:app --reload
```

In the second terminal:

```powershell
python -m streamlit run streamlit_app.py
```

The frontend uses `http://127.0.0.1:8000` by default. To use another backend
address, set `INVENTORY_API_URL` before launching Streamlit:

```powershell
$env:INVENTORY_API_URL = "http://localhost:8000"
python -m streamlit run streamlit_app.py
```

Product value calculations follow the backend's human-approval interrupt:
review the prompt and choose **Approve calculation** or **Decline**. Each chat
uses its own backend thread ID. Clearing a conversation starts a new thread,
since the API does not expose a thread-reset endpoint.