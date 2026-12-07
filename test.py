from google import genai
from dotenv import load_dotenv
import os
import psycopg
from pgvector import Vector
from pathlib import Path
from enum import StrEnum
from google.genai import types
from pgvector.psycopg import register_vector
import sys
load_dotenv()

BASE_URL = Path(__file__).resolve().parent

database_url = os.environ["DATABASE_URL"]
DIMENSIONS = 768

class EmbedTaskType(StrEnum):
    RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
    RETRIEVAL_QUERY = "RETRIEVAL_QUERY"

def embed(texts:list[str],task_type:EmbedTaskType)->list[list[float]]:
    with genai.Client(api_key=os.environ["GOOGLE_API_KEY"]) as client:
        response = client.models.embed_content(
            model="gemini-embedding-001",
            contents=texts,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=DIMENSIONS,
            )
        )
        return [chunk.values for chunk in response.embeddings]
    

def index_documents():
    paths = (BASE_URL / "data" / "docs").glob("*")
    texts = [doc.read_text(encoding="utf-8") for doc in paths]
    with psycopg.connect(database_url) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS chunks(
               id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
               content TEXT NOT NULL,
               embedding vector({DIMENSIONS}) NOT NULL 
                
                
            )

            """
        )
        
        vectors = embed(texts=texts,task_type=EmbedTaskType.RETRIEVAL_DOCUMENT)
        
        for text,vector in zip(texts,vectors):
            conn.execute(
             
                
                """
                INSERT INTO chunks(content,embedding)
                VALUES(%s,%s)
                
                
                """,(text,vector)
            )
        

def search(question:str,top_k:int = 3):
    vector = embed(texts=[question],task_type=EmbedTaskType.RETRIEVAL_QUERY)[0]
    with psycopg.connect(database_url) as conn:
        register_vector(conn)
        
        return conn.execute(
            """
            SELECT id,content,embedding <=> %s AS distances
            FROM chunks
            ORDER BY distances
            LIMIT %s        
            """,(Vector(vector),top_k)
        ).fetchall()



def main():
    if "index" in sys.argv:
        index_documents()
        return
    
    while True:
        question = input("введите вопрос: ")
        for id,content,distance, in search(question=question):
            print(f"ID:{id} | Distance: {distance:.4f}")
            print(content)
            print("------------------------")
                        
                        
if __name__ == "__main__":
    main()
    
        
        
        
    
        