# Intelligent Product Recommendation System

This project implements an intelligent product recommendation system leveraging a combination of large language models (LLMs), vector databases, and traditional relational databases. It allows users to get product recommendations based on a given product, by first generating SQL queries from natural language, executing them against a PostgreSQL database, and then using an LLM to generate further product recommendations.

## Features
*   **Natural Language to SQL:** Converts natural language search queries into executable SQL queries to filter product data.
*   **Contextual SQL Generation:** Utilizes ChromaDB to retrieve positive and negative examples for more accurate SQL query generation by the LLM.
*   **LLM-Powered Recommendations:** Employs a Groq LLM to suggest related products based on a given product title.
*   **PostgreSQL Integration:** Stores and retrieves product information from a PostgreSQL database.
*   **Sentence Transformer Embeddings:** Uses `all-MiniLM-L6-v2` for efficient semantic search of queries.

## Setup and Installation

To set up and run this project locally, follow these steps:

### Prerequisites

*   Python 3.8+
*   PostgreSQL
*   Groq API Key


### 2. Create a virtual environment and activate it:

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install the required Python packages:

```bash
pip install -r requirements.txt
```

### 4. Set up your PostgreSQL database:

*   Create a database named `search_engine`.
*   run the database.py script
*   Update the `db_params` dictionary in `main.py` (and `sql_query.py`) with your PostgreSQL credentials.

```python
# main.py (and sql_query.py)
db_params = {
    'dbname': 'search_engine',
    'user': 'your_username',
    'password': 'your_password',
    'host': 'localhost',
    'port': '5432'
}
```

*   You will need to create a `products` table with the following schema:
    ```sql
    CREATE TABLE products (
        product_id SERIAL PRIMARY KEY,
        gender VARCHAR(50),
        category VARCHAR(50),
        subcategory VARCHAR(50),
        product_type VARCHAR(100),
        colour VARCHAR(50),
        usage VARCHAR(50),
        product_title VARCHAR(255)
    );
    ```
*   Populate the `products` table with your product data (e.g., from `products.csv`). You might need a separate script for this.

### 5. Set your Groq API Key:

Create a `.env` file in the root directory of the project and add your Groq API key:

```
GROQ_API_KEY=your_groq_api_key_here
```

## Usage

To run the recommendation system, execute the `main.py` script:

```bash
python main.py
```

The `main.py` script contains an example usage within the `if __name__ == "__main__":` block:

```python
# ...
if __name__ == "__main__":
    current_product_example = "Men's Denim Jeans"
    recs = get_product_recommendations(current_product_example)
    print(f"Recommendations for '{current_product_example}':")
    if recs:
        for product_title, category in recs:
            print(f"- Product: {product_title}, Category: {category}")
    else:
        print("No product details found for recommendations.")
```

