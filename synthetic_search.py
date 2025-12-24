import psycopg2
import os
from groq import Groq
from concurrent.futures import ThreadPoolExecutor
import time
import instructor
from pydantic import BaseModel

from typing import List


class Query(BaseModel):
    query:str

class Queries(BaseModel):
    product_title: str
    positive: List[Query]
    negative: List[Query]

# Database connection parameters
db_params = {
    'dbname': 'search_engine',
    'user': 'rangasaiyalaka',
    'password': 'rangasai@123',
    'host': 'localhost',
    'port': '5432'
}

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
client = instructor.from_groq(client)

def create_synthetic_queries_table():
    conn = psycopg2.connect(**db_params)
    cursor = conn.cursor()
    
    create_table_query = '''
    CREATE TABLE IF NOT EXISTS synthetic_queries (
        id SERIAL PRIMARY KEY,
        product_id INTEGER,
        category VARCHAR(50),
        search_query TEXT,
        product_title TEXT,
        FOREIGN KEY (product_id) REFERENCES products(product_id)
    );
    '''
    cursor.execute(create_table_query)
    conn.commit()
    cursor.close()
    conn.close()

def generate_queries(product_id, product_title):
    try:
        results = client.chat.completions.create(
            model="gemma2-9b-it",
            messages=[
                {
                    "role": "user",
                    "content": f"You are simulating real search queries from users browsing an online fashion store.\n\nGiven a product, generate two sets of 7 short queries each:\n\n1. **Positive Queries**  \n   - Search queries from users trying to find this exact product.  \n   - Use casual, unstructured, real-world language — like someone typing into a search bar.  \n   - Include realistic variations such as pricing intent (\"cheap\", \"budget\", \"under $100\"), sales-driven intent (\"best deal\", \"discounted\", \"new drop\"), style-related modifiers (\"retro\", \"minimal\", \"trendy\"), or use-case intent (\"for everyday\", \"streetwear\", \"for college\").  \n   - Vary tone and phrasing. Don't repeat specific words across queries.\n\n2. **Negative Queries**  \n   - Queries that sound similar or related, but are clearly not targeting this product.  \n   - These may mismatch in gender, brand, product type, or use-case.  \n   - Still written like real search queries. May also include misleading keywords or intent (e.g. \"for gym\", \"kids shoes\", \"Nike version\", \"flip flops\", \"for hiking\").\n\n**Do not reuse exact keywords from the prompt above. Be creative and vary the language.**\n\nProduct:\n\"{product_title}\"\n"
                }
            ],
            temperature=1.2,

            response_model=Queries,
        )
        return results
    except Exception as e:
        print(f"Error generating queries for product {product_id}: {e}")
        return None

def process_product(product):
    product_id, product_title = product
    try:
        response = generate_queries(product_id, product_title)
        if response:
            queries = []
            # Process positive queries
            for query in response.positive:
                queries.append((product_id, 'positive', query.query, product_title))
            
            # Process negative queries
            for query in response.negative:
                queries.append((product_id, 'negative', query.query, product_title))
            
            return queries
    except Exception as e:
        print(f"Error processing product {product_id}: {e}")
    return []

def main():
    # Create the synthetic queries table
    create_synthetic_queries_table()
    
    # Connect to the database
    conn = psycopg2.connect(**db_params)
    cursor = conn.cursor()
    
    # Fetch all products
    cursor.execute("""
        SELECT p.product_id, p.product_title 
        FROM products p
        LEFT JOIN synthetic_queries sq ON p.product_id = sq.product_id
        WHERE sq.product_id IS NULL
        AND p.gender = 'Boys';
    """)
    products = cursor.fetchall()
    
    processed_count = 0
    
    for product in products:
        queries = process_product(product)
        if queries:
            for query in queries:
                cursor.execute("""
                INSERT INTO synthetic_queries (product_id, category, search_query, product_title)
                VALUES (%s, %s, %s, %s);
                """, query)
            conn.commit()
        else:
            break
        processed_count += 1
        if processed_count % 10 == 0:  # Print progress every 10 products
            print(f"Processed {processed_count}/{len(products)} products")
    
    cursor.close()
    conn.close()
    print("Synthetic queries generation completed.")

if __name__ == "__main__":
    main()
