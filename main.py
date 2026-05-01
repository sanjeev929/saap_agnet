from fastapi import FastAPI
import chromadb
from sentence_transformers import SentenceTransformer
import requests
import time

app = FastAPI()

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.Client()
collection = client.get_or_create_collection(name="schema")

schema_data = [
    {
        "id": "1",
        "text": "Table: outward_header Column: docentry primary key sales order id document id"
    },
    {
        "id": "2",
        "text": "Table: outward_header Column: docdate sales date order date transaction date"
    },
    {
        "id": "3",
        "text": "Table: outward_header Column: cardcode customer code vendor code supplier id"
    },
    {
        "id": "4",
        "text": "Table: outward_header Column: cardname customer name vendor name supplier name party name"
    },
    {
        "id": "5",
        "text": "Table: outwardline Column: quantity sales quantity total items sold dispatch quantity"
    },
    {
        "id": "6",
        "text": "Table: outwardline Column: itemcode product code item id sku"
    },
    {
        "id": "7",
        "text": "Table: outwardline Column: docentry foreign key join outward_header sales relation"
    }
]

if collection.count() == 0:
    for item in schema_data:
        emb = embedding_model.encode(item["text"]).tolist()

        collection.add(
            ids=[item["id"]],
            embeddings=[emb],
            documents=[item["text"]]
        )

def get_schema_from_rag(query: str):
    query_emb = embedding_model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_emb],
        n_results=5
    )

    docs = results["documents"][0]

    tables = {}
    
    for doc in docs:
        parts = doc.split("Column:")
        
        table = parts[0].replace("Table:", "").strip()
        column = parts[1].strip().split()[0]

        if table not in tables:
            tables[table] = []

        tables[table].append(column)

    context = ""
    for table, cols in tables.items():
        context += f"\nTable: {table}\nColumns:\n"
        for col in set(cols):
            context += f"- {col}\n"

    return context.strip()

def generate_sql_from_llm(query: str, context: str):
    prompt = f"""
You are a SAP HANA SQL generator.

Rules:
- Use ONLY given tables and columns
- Output ONLY SQL query
- No explanation

Schema:
{context}

Question:
{query}
"""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3:8b",
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0,
                "num_predict": 120
            }
        }
    )

    return response.json()["response"]

@app.post("/generate-sql/")
def generate_sql(query: str):
    start_total = time.time()
    schema_context = get_schema_from_rag(query)
    sql_query = generate_sql_from_llm(query, schema_context)
    end_total = time.time()

    return {
        "query": query,
        "schema": schema_context,
        "sql": sql_query,
        "end_total":end_total - start_total
    }