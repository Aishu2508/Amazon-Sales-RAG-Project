import pandas as pd
import uuid
import weaviate

from sentence_transformers import SentenceTransformer
from weaviate.classes.config import Property, DataType

COLLECTION_NAME = "AmazonProducts"

client = weaviate.connect_to_local()

model = SentenceTransformer("all-MiniLM-L6-v2")

try:

    if client.collections.exists(COLLECTION_NAME):
        client.collections.delete(COLLECTION_NAME)

    collection = client.collections.create(
        name=COLLECTION_NAME,
        vectorizer_config=None,
        properties=[
            Property(name="product_name", data_type=DataType.TEXT),
            Property(name="category", data_type=DataType.TEXT),
            Property(name="price", data_type=DataType.TEXT),
            Property(name="rating", data_type=DataType.TEXT),
            Property(name="discount", data_type=DataType.TEXT),
            Property(name="chunk_text", data_type=DataType.TEXT)
        ]
    )

    df = pd.read_csv(r"C:\Users\DELL\Downloads\archive (4)\amazon.csv")

    for _, row in df.iterrows():

        chunk = (
            f"Product: {row['product_name']} "
            f"Category: {str(row['category']).split('|')[0]} "
            f"Price: {row['discounted_price']} "
            f"Rating: {row['rating']} "
            f"Discount: {row['discount_percentage']}"
        )

        vector = model.encode(chunk).tolist()

        collection.data.insert(
            properties={
                "product_name": str(row["product_name"]),
                "category": str(row["category"]),
                "price": str(row["discounted_price"]),
                "rating": str(row["rating"]),
                "discount": str(row["discount_percentage"]),
                "chunk_text": chunk
            },
            vector=vector,
            uuid=str(uuid.uuid4())
        )

    print("Amazon Product Data Ingested Successfully")

finally:
    client.close()