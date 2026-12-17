install:
	pip install -e ".[dev,api,ui]"
test:
	pytest
lint:
	ruff check .
api:
	uvicorn rag_qa.api:app --port 8000
ui:
	streamlit run app/streamlit_app.py
