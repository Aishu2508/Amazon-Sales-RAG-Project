from fastapi import FastAPI
import weaviate
import ollama
import re

from sentence_transformers import SentenceTransformer

app = FastAPI()

COLLECTION_NAME = "AmazonProducts"

MODELS = [
    "tinyllama",
    "qwen2.5:0.5b",
    "smollm2:360m"
]

client = weaviate.connect_to_local()

embed_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


def extract_score(text):

    nums = re.findall(r"\d+", text)

    if nums:
        score = float(nums[0])

        if score > 100:
            score = 100

        return score

    return 50.0


@app.get("/recommend")
def recommend(user_query: str):

    collection = client.collections.get(
        COLLECTION_NAME
    )

    query_vector = embed_model.encode(
        user_query
    ).tolist()

    results = collection.query.near_vector(
        near_vector=query_vector,
        limit=5
    )

    all_chunks_created = {}
    retrieved_chunks = {}

    recommendations = []

    count = 1

    # same structure as screenshot
    for obj in results.objects:

        chunk = obj.properties["chunk_text"]

        all_chunks_created[
            f"chunk{count}"
        ] = chunk

        retrieved_chunks[
            f"retrieved_chunk{count}"
        ] = chunk

        count += 1

    # one model per retrieved product
    for idx, obj in enumerate(results.objects[:3]):

        model_name = MODELS[idx]

        chunk = obj.properties["chunk_text"]

        prompt = f"""
User Query:
{user_query}

Product:
{chunk}

Give suitability score between 0 and 100.

Return ONLY number.
"""

        response = ollama.chat(
            model=model_name,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        score = extract_score(
            response["message"]["content"]
        )

        recommendations.append({

            "model_name":
            model_name,

            "product_name":
            obj.properties["product_name"],

            "category":
            obj.properties["category"],

            "price":
            obj.properties["price"],

            "rating":
            obj.properties["rating"],

            "discount":
            obj.properties["discount"],

            "score":
            score
        })

    recommendations.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return {

        "user_query":
        user_query,

        "all_chunks_created":
        all_chunks_created,

        "retrieved_chunks":
        retrieved_chunks,

        "top_most_recommendation":
        recommendations[0],

        "total_suggestions":
        len(recommendations),

        "all_ranked_suggestions":
        recommendations
    }