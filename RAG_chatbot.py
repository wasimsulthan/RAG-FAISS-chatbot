import os
import pandas as pd
import numpy as np
import torch
import psycopg2
from psycopg2.extras import execute_values
from transformers import DPRContextEncoderTokenizer, DPRContextEncoder
from transformers import DPRQuestionEncoderTokenizer, DPRQuestionEncoder
from transformers import BartForConditionalGeneration, BartTokenizer


# Database configuration
DB_CONFIG = {
    'host': 'localhost',
    'port': 6024,
    'database': 'langchain',
    'user': 'langchain',
    'password': 'langchain'
}


def init_database():
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    cur.execute("""
        CREATE TABLE IF NOT EXISTS document_embeddings (
            id SERIAL PRIMARY KEY,
            title TEXT NOT NULL,
            article TEXT NOT NULL,
            combined_text TEXT NOT NULL,
            embedding vector(768)
        );
    """)

    cur.execute("""
        CREATE INDEX IF NOT EXISTS document_embeddings_embedding_idx
        ON document_embeddings
        USING ivfflat (embedding vector_l2_ops)
        WITH (lists = 100);
    """)

    conn.commit()
    cur.close()
    conn.close()


def load_data(filename):
    """Load data from CSV or JSON file"""
    if filename.endswith(".csv"):
        data = pd.read_csv(filename, on_bad_lines='skip')
    elif filename.endswith(".json"):
        data = pd.read_json(filename)
    else:
        raise ValueError("File must be .csv or .json")
    
    return data  


def prepare_documents(data):
    if 'title' not in data.columns or 'article' not in data.columns:
        available_cols = data.columns.tolist()
        raise ValueError(f"Columns 'title' and 'article' not found. Available columns: {available_cols}")
    
    documents = []
    titles = []
    articles = []
    
    for idx, row in data.iterrows():
        title = str(row['title']) if pd.notna(row['title']) else ""
        article = str(row['article']) if pd.notna(row['article']) else ""
        
        # Skip empty rows
        if not title.strip() and not article.strip():
            continue
        
        # Combine title and article
        combined = f"{title.strip()}. {article.strip()}".strip()
        
        documents.append(combined)
        titles.append(title.strip())
        articles.append(article.strip())
    
    return documents, titles, articles


def generate_context_token_n_embed(documents, batch_size=16):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    context_tokenizer = DPRContextEncoderTokenizer.from_pretrained("facebook/dpr-ctx_encoder-single-nq-base")
    context_embed_model = DPRContextEncoder.from_pretrained("facebook/dpr-ctx_encoder-single-nq-base")
    context_embed_model.to(device)
    context_embed_model.eval()

    all_embeddings = []
    for start in range(0, len(documents), batch_size):
        batch = documents[start:start + batch_size]
        context_tokens = context_tokenizer(
            batch,
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=512
        )
        context_tokens = {k: v.to(device) for k, v in context_tokens.items()}

        with torch.no_grad():
            batch_embedding = context_embed_model(**context_tokens).pooler_output
            all_embeddings.append(batch_embedding.cpu())

    # Free GPU memory before returning
    del context_embed_model
    torch.cuda.empty_cache()

    context_embedding = torch.cat(all_embeddings, dim=0).numpy()
    return context_embedding


def generate_question_token_n_embed(question):
    """Generate question embedding using GPU if available"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    question_tokenizer = DPRQuestionEncoderTokenizer.from_pretrained("facebook/dpr-question_encoder-single-nq-base")
    question_encoder = DPRQuestionEncoder.from_pretrained("facebook/dpr-question_encoder-single-nq-base")
    question_encoder.to(device)
    question_encoder.eval()

    question_tokens = question_tokenizer(question, return_tensors="pt")
    question_tokens = {k: v.to(device) for k, v in question_tokens.items()}

    with torch.no_grad():
        question_embedding = question_encoder(**question_tokens).pooler_output
        question_embedding = question_embedding.cpu().detach().numpy()

    # Free GPU memory before BART loads
    del question_encoder
    torch.cuda.empty_cache()

    return question_embedding, question_tokens


def save_embeddings_to_db(context_embeddings, documents, titles, articles):
    
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()
    
    data = []
    for title, article, combined, embedding in zip(titles, articles, documents, context_embeddings):
        embedding_list = embedding.tolist()
        data.append((title, article, combined, embedding_list))
    
    execute_values(
        cur,
        "INSERT INTO document_embeddings (title, article, combined_text, embedding) VALUES %s",
        data,
        template="(%s, %s, %s, %s::vector)"
    )
    
    conn.commit()
    cur.close()
    conn.close()


def retrieve_from_db(question, top_k=3):
    question_embedding, _ = generate_question_token_n_embed(question)
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()
    
    embedding_list = question_embedding[0].tolist()
    
    cur.execute("""
        SELECT id, title, article, combined_text, embedding <-> %s::vector AS distance
        FROM document_embeddings
        ORDER BY embedding <-> %s::vector
        LIMIT %s
    """, (embedding_list, embedding_list, top_k))
    
    results = cur.fetchall()
    cur.close()
    conn.close()
    
    bart_tokenizer = BartTokenizer.from_pretrained('facebook/bart-large-cnn')
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bart_model = BartForConditionalGeneration.from_pretrained(
        'facebook/bart-large-cnn',
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32
    )
    bart_model.to(device)
    bart_model.eval()
    
    answers = []
    
    for rank, (doc_id, title, article, _, distance) in enumerate(results, 1):
        input_text = f"Question: {question}\n\nTitle: {title}\n\nArticle: {article}\n\nAnswer:"
        
        inputs = bart_tokenizer(
            input_text,
            max_length=1024,
            truncation=True,
            return_tensors="pt"
        ).to(device)
        
        with torch.no_grad():
            output = bart_model.generate(
                inputs['input_ids'],
                max_length=200,
                min_length=20,
                num_beams=5,
                length_penalty=1.0,
                early_stopping=True,
                no_repeat_ngram_size=3,
                temperature=0.7
            )
        
        answer = bart_tokenizer.decode(output[0], skip_special_tokens=True)
        
        answers.append({
            'rank': rank,
            'doc_id': doc_id,
            'title': title,
            'article': article,
            'answer': answer,
            'distance': float(distance)
        })
    
    del bart_model
    torch.cuda.empty_cache()

    return answers


def count_documents():
    """Count total documents in database"""
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()
    
    cur.execute("SELECT COUNT(*) FROM document_embeddings")
    count = cur.fetchone()[0]
    
    cur.close()
    conn.close()
    
    return count



def main():
    init_database()
    doc_count = count_documents()
    if doc_count == 0:
        data = load_data("articles.csv")
        documents, titles, articles = prepare_documents(data)
        context_embeddings = generate_context_token_n_embed(documents)
        save_embeddings_to_db(context_embeddings, documents, titles, articles)

    print("RAG Chatbot ready. Type 'q' to exit.\n")
    while True:
        question = input("Question: ").strip()
        if question.lower() == 'q':
            break
        if not question:
            continue
        answers = retrieve_from_db(question, top_k=3)
        print(f"\nBest Answer:\nTitle: {answers[0]['title']}\n{answers[0]['answer']}\n")


if __name__ == "__main__":
    main()
    