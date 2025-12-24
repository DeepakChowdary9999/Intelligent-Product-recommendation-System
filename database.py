import psycopg2
import pandas as pd
# Database connection parameters
db_params = {
    'dbname': 'search_engine',
    'user': 'rangasaiyalaka',
    'password': 'rangasai@123',
    'host': 'localhost',
    'port': '5432'
}

# Path to your CSV file
csv_file_path = 'fashion.csv'

def import_csv_to_postgres(csv_file_path, db_params):
    df = pd.read_csv(csv_file_path)

    conn = psycopg2.connect(**db_params)
    cursor = conn.cursor()

    create_table_query = '''
    CREATE TABLE IF NOT EXISTS fashion_products (
        ProductId INTEGER PRIMARY KEY,
        Gender VARCHAR(20),
        Category VARCHAR(50),
        SubCategory VARCHAR(50),
        ProductType VARCHAR(50),
        Colour VARCHAR(30),
        Usage VARCHAR(30),
        ProductTitle TEXT,
        Image VARCHAR(100),
        ImageURL TEXT
    );
    '''
    cursor.execute(create_table_query)

    for index, row in df.iterrows():
        insert_query = '''
        INSERT INTO fashion_products (ProductId, Gender, Category, SubCategory, ProductType, Colour, Usage, ProductTitle, Image, ImageURL)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (ProductId) DO NOTHING;
        '''
        cursor.execute(insert_query, (
            row['ProductId'], row['Gender'], row['Category'], row['SubCategory'],
            row['ProductType'], row['Colour'], row['Usage'], row['ProductTitle'],
            row['Image'], row['ImageURL']
        ))

    conn.commit()
    print("Data import completed successfully.")
    cursor.close()
    conn.close()

import_csv_to_postgres(csv_file_path, db_params)
