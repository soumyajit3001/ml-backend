# Backend for Autonomous ML Pipeline Builder

This directory contains the FastAPI backend for the Autonomous ML Pipeline Builder.

## Project Structure
- `main.py`: The core FastAPI application containing the `app` instance and all API routes (e.g., `/upload`).
- `requirements.txt`: Lists all Python dependencies required to run the backend.

## Setup and Installation

1. Navigate to the backend directory:
   ```bash
   cd backend
   ```
2. (Optional but recommended) Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```
3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Running the Application

To start the development server, run the following command:

```bash
python -m uvicorn main:app --reload
```

The API will be available at `http://127.0.0.1:8000`.
You can access the interactive API documentation at `http://127.0.0.1:8000/docs`.
