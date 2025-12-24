import os
import psycopg2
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

class Query(BaseModel):
    sql_query: str

class Recommendations(BaseModel):
    product_recommendations: list[str]

# Global variable for SQL error count (used by try_execute)
sql_error_count = 0

# SQL execution helper (copied from sql_query.py)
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

# SQL prompt generation (copied from sql_query.py)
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
* product_type (VARCHAR):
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

1. The SELECT statement should only include 'product_title' and 'category'.
2. Only use the exact column names and allowed values above.
3. Do not use or assume any additional columns (e.g. price, brand, discount, etc.).
4. Do not include any IS NULL or IS NOT NULL conditions.
5. Only include filters that directly match values in the allowed list.
6. If a word in the prompt does not match any allowed value, ignore it.
7. Output only the final SQL query. No explanation. No formatting.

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

# Chroma example retriever (copied from sql_query.py)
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

# Schema (copied from sql_query.py)
schema = """
- product_id (INTEGER)
- gender (VARCHAR)
- category (VARCHAR)
- subcategory (VARCHAR)
- product_type (VARCHAR)
- colour (VARCHAR)
- usage (VARCHAR)
"""

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
client = instructor.from_groq(client)

def get_product_recommendations(current_product: str) -> list[tuple]:
    # First, get product names from LLM for recommendations
    recommendation_prompt = f"""You are an expert in product recommendations.
Given the current product: "{current_product}", suggest 10 other products that the current product might pair well with. 
for example if the current product is "Men's Casual Shoes", the recommendations might be "Men's Formal Shoes", "Men's Sports Shoes", "Men's Sandals", "Men's Flip Flops", "Men's Boots", "Men's Sneakers", "Men's Loafers", "Men's Oxfords", "Men's Derby Shoes", "Men's Moccasins".
Provide only the names of the products, one per line.
Do not include any additional text or explanations.
"""
    all_recommended_products_details = []
    try:
        recommendations_llm = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": recommendation_prompt}],
            temperature=0.7,
            response_model=Recommendations
        )
        product_names = recommendations_llm.product_recommendations

        if not product_names:
            print("No product names recommended by LLM.")
            return []

        for product_name in product_names:
            # Construct a natural language query for SQL generation for each product
            sql_natural_query = f"Find product with title: {product_name}"

            # Retrieve examples from ChromaDB for SQL generation
            positives, negatives = retrieve_examples_from_chroma(sql_natural_query)

            # Generate SQL prompt using the imported function
            sql_generation_prompt = generate_sql_prompt(schema, sql_natural_query, positives, negatives)

            # Call LLM to get SQL query for the individual product
            sql_query_obj = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role": "user", "content": sql_generation_prompt}],
                temperature=0,
                response_model=Query
            )
            sql_string = sql_query_obj.sql_query
            print(f"Generated SQL for '{product_name}': {sql_string}")

            # Execute the SQL query and get results using the imported try_execute
            result, success = try_execute(sql_string, sql_generation_prompt)
            
            if success and result:
                # Assuming the SQL query now selects only 'product_title' and 'category'
                for row in result:
                    if len(row) >= 2:
                        product_title = row[0] 
                        category = row[1]   
                        all_recommended_products_details.append((product_title, category))
                    else:
                        print(f"Unexpected result format for '{product_name}': {row}")
            else:
                print(f"No details found for '{product_name}' or SQL error occurred.")

        return all_recommended_products_details

    except Exception as e:
        print(f"Groq API error or other error: {e}")
        return []

if __name__ == "__main__":
    # Example usage
    current_product_example = "Men's Denim Jeans"
    recs = get_product_recommendations(current_product_example)
    print(f"Recommendations for '{current_product_example}':")
    if recs:
        for product_title, category in recs:
            print(f"- Product: {product_title}, Category: {category}")
    else:
        print("No product details found for recommendations.")

# Close DB connection (from sql_query.py)
conn.close()