import os
import uuid
import psycopg2
from sentence_transformers import SentenceTransformer
import numpy as np
from groq import Groq
from pydantic import BaseModel
import instructor
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
# Database credentials
db_params = {
    'dbname': 'search_engine',
    'user': 'rangasaiyalaka',
    'password': 'rangasai@123',
    'host': 'localhost',
    'port': '5432'
}

class Query(BaseModel):
    sql_query: str

# Initialize Chroma and SBERT
embedding_function = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection(
    name="search_queries",
    embedding_function=embedding_function
)

# Connect to PostgreSQL
conn = psycopg2.connect(**db_params)
cursor = conn.cursor()

# Load queries from DB
cursor.execute("SELECT id, search_query, product_title FROM synthetic_queries WHERE category = 'positive' LIMIT 1000;")
queries = [(row[0], row[1],row[2]) for row in cursor.fetchall()]  # Fetch ID and query

# SQL execution helper
def try_execute(sql,prompt):
    global sql_error_count
    try:
        cursor.execute(sql)
        rows = cursor.fetchall()
        return (rows if rows else None), True
    except Exception as e:
        print(f"SQL Error: {e}")
        conn.rollback()  # Rollback on error
        sql_error_count += 1    # Increment error count on failure

        print("PROMPT:",prompt)
        return None, False

# SQL prompt generation
def generate_sql_prompt(schema, current_query, positives, negatives):
    unique_values = """
You are an expert in writing SQL queries. Given a natural language search prompt, write an SQL query to filter the products table using only the following columns and their exact allowed values:

Table: products

* gender (VARCHAR):
  Girls, Boys, Men, Women
* category (VARCHAR):
  Apparel, Footwear
* subcategory (VARCHAR):
  Topwear, Bottomwear, Dress, Innerwear, Socks, Apparel Set, Shoes, Flip Flops, Sandal
* product\_type (VARCHAR):
  Tops, Capris, Dresses, Shorts, Tshirts, Skirts, Jeans, Leggings, Innerwear Vests, Rompers, Lehenga Choli, Salwar, Booties, Clothing Set, Trousers, Shirts, Jackets, Kurtas, Sweatshirts, Kurta Sets, Churidar, Waistcoat, Blazers, Casual Shoes, Flip Flops, Sandals, Formal Shoes, Sports Shoes, Sports Sandals, Flats, Heels
* colour (VARCHAR):
  White, Black, Blue, Pink, Red, Olive, Yellow, Navy Blue, Magenta, Grey, Green, Orange, Purple, Turquoise Blue, Peach, Off White, Teal, Sea Green, Lime Green, Brown, Lavender, Beige, Khaki, Multi, Maroon, Cream, Rust, Grey Melange, Silver, Tan, Charcoal, Mushroom Brown, Copper, Gold, Bronze, Taupe, Metallic, Mustard, Nude
* usage (VARCHAR):
  Casual, Ethnic, Sports, Formal, Smart Casual, Party


  The Database has values: 
{
    "Girls": {
        "Apparel": {
            "Topwear": {
                "Tops": [
                    "Casual"
                ],
                "Tshirts": [
                    "Casual"
                ],
                "Rompers": [
                    "Casual"
                ],
                "Lehenga Choli": [
                    "Ethnic"
                ],
                "Shirts": [
                    "Casual"
                ]
            },
            "Bottomwear": {
                "Capris": [
                    "Casual"
                ],
                "Shorts": [
                    "Casual"
                ],
                "Skirts": [
                    "Casual"
                ],
                "Jeans": [
                    "Casual"
                ],
                "Leggings": [
                    "Casual"
                ],
                "Salwar": [
                    "Ethnic"
                ],
                "Trousers": [
                    "Casual"
                ]
            },
            "Dress": {
                "Dresses": [
                    "Casual"
                ]
            },
            "Innerwear": {
                "Innerwear Vests": [
                    "Casual"
                ]
            },
            "Socks": {
                "Booties": [
                    "Casual"
                ]
            },
            "Apparel Set": {
                "Clothing Set": [
                    "Casual"
                ]
            }
        }
    },
    "Boys": {
        "Apparel": {
            "Topwear": {
                "Tshirts": [
                    "Sports",
                    "Casual"
                ],
                "Shirts": [
                    "Casual"
                ],
                "Jackets": [
                    "Casual"
                ],
                "Kurtas": [
                    "Ethnic"
                ],
                "Sweatshirts": [
                    "Casual"
                ],
                "Waistcoat": [
                    "Casual"
                ],
                "Rompers": [
                    "Casual"
                ],
                "Blazers": [
                    "Casual"
                ]
            },
            "Bottomwear": {
                "Jeans": [
                    "Casual"
                ],
                "Shorts": [
                    "Sports",
                    "Casual"
                ],
                "Capris": [
                    "Casual"
                ],
                "Churidar": [
                    "Ethnic"
                ],
                "Leggings": [
                    "Casual"
                ],
                "Trousers": [
                    "Casual"
                ]
            },
            "Socks": {
                "Booties": [
                    "Casual"
                ]
            },
            "Apparel Set": {
                "Kurta Sets": [
                    "Ethnic"
                ],
                "Clothing Set": [
                    "Casual"
                ]
            },
            "Innerwear": {
                "Innerwear Vests": [
                    "Casual"
                ]
            }
        }
    },
    "Men": {
        "Footwear": {
            "Shoes": {
                "Casual Shoes": [
                    "Smart Casual",
                    "Casual"
                ],
                "Formal Shoes": [
                    "Formal",
                    "Casual"
                ],
                "Sports Shoes": [
                    "Sports",
                    "Casual"
                ]
            },
            "Flip Flops": {
                "Flip Flops": [
                    "Casual"
                ]
            },
            "Sandal": {
                "Sandals": [
                    "Formal",
                    "Sports",
                    "Casual"
                ],
                "Sports Sandals": [
                    "Casual"
                ]
            }
        }
    },
    "Women": {
        "Footwear": {
            "Shoes": {
                "Flats": [
                    "Sports",
                    "Casual"
                ],
                "Heels": [
                    "Formal",
                    "Party",
                    "Casual"
                ],
                "Casual Shoes": [
                    "Sports",
                    "Casual"
                ],
                "Sports Shoes": [
                    "Sports",
                    "Casual"
                ]
            },
            "Sandal": {
                "Sandals": [
                    "Casual"
                ],
                "Sports Sandals": [
                    "Sports",
                    "Casual"
                ]
            },
            "Flip Flops": {
                "Flip Flops": [
                    "Casual"
                ]
            }
        }
    }
}


Rules for SQL generation:

1. Only use the exact column names and allowed values above.
2. Do not use or assume any additional columns (e.g. price, brand, discount, etc.).
3. Do not include any IS NULL or IS NOT NULL conditions.
4. Only include filters that directly match values in the allowed list.
5. If a word in the prompt does not match any allowed value, ignore it.
6. Output only the final SQL query. No explanation. No formatting.

"""
    examples = ""
    if positives or negatives:
        examples+="Examples \n"
    if positives:
        examples+="Example of a good Query:"
        for q in positives:
            examples += f"{{\nQuery: {q['query']}\nSQL: {q['sql']}}}\n"
    if negatives:
        examples+="Example of what NOT to do:"
        for q in negatives:
            examples += f"{{\nQuery: {q['query']}\nSQL: {q['sql']}}}\n"

    # print("EXAMPLES",examples)
    final_prompt = """Now process this search prompt: """
    return unique_values + examples +final_prompt + current_query
# Chroma example retriever
def retrieve_examples_from_chroma(query_text, k=3):
    results = collection.query(query_texts=[query_text], n_results=k)
    positives = []
    negatives = []
    for i in range(len(results["documents"][0])):
        meta = results["metadatas"][0][i]
        example = {
            "query": meta["query"],
            "sql": meta["sql"],
            "label": meta["label"]
        }
        if meta["label"] == "positive":
            positives.append(example)
        else:
            negatives.append(example)
    return positives[:3], negatives[:3]

# Main loop
schema = """
- product_id (INTEGER)
- gender (VARCHAR)
- category (VARCHAR)
- subcategory (VARCHAR)
- product_type (VARCHAR)
- colour (VARCHAR)
- usage (VARCHAR)
"""

total_queries = 0
sql_error_count = 0
empty_sql=0
wrong_product=0

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
client = instructor.from_groq(client)

for query_id, query,product_title in queries:

    print("QUERY COUNT",total_queries)
    print("QUERY",query)
    total_queries += 1

    # Check if SQL already exists for this query
    cursor.execute("SELECT sql FROM synthetic_queries WHERE id = %s;", (query_id,))
    existing_sql = cursor.fetchone()

    if existing_sql and existing_sql[0]:
        # print(f"Skipping query ID {query_id} as it already has an SQL: {existing_sql[0]}")
        continue

    positives, negatives = retrieve_examples_from_chroma(query)
    prompt = generate_sql_prompt(schema, query, positives, negatives)

    try:
        sql_query = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            response_model=Query
        )
        # print("SQL:", sql_query.sql_query)
        sql_string = sql_query.sql_query
    except Exception as e:
        print(f"Groq API error: {e}")
        continue

    # Execute the SQL query and get results


    result, success = try_execute(sql_string,prompt)
    
    # Check if the product is in the results

    label = 'positive' if success and result else 'negative'

    print("SQL_string:",sql_string)
    if result:

        # result is a list of tuples; check if the query string appears in any field of any row
        product_found = any(product_title in str(field) for row in result for field in row)
        print("Product found",product_found)
    # Categorize the example based on whether the product is found

        if not product_found:
            wrong_product+=1

        label = 'positive' if product_found else 'negative'
    
    if not result:

        print("ERROR ")
        empty_sql+=1

        print(empty_sql)
        
    # Update the SQL in the database
    if success:
        cursor.execute("""
            UPDATE synthetic_queries
            SET sql = %s
            WHERE id = %s;
        """, (sql_string, query_id))
        conn.commit()

    # Add to Chroma collection
    collection.add(
        documents=[query],
        metadatas=[{
            "query": query,
            "sql": sql_string,
            "label": label
        }],
        ids=[str(uuid.uuid4())]
    )

    if total_queries % 10 == 0:

        
        sql_error_rate = (sql_error_count+empty_sql / total_queries) * 100
        print(f"Processed {total_queries} queries with {sql_error_count} and {empty_sql} and {wrong_product} Empty SQL errors. Error rate: {sql_error_rate:.2f}%")

# Final stats
sql_error_rate = (sql_error_count / total_queries) * 100
print(sql_error_count, sql_error_rate)

# Close DB connection
conn.close()
