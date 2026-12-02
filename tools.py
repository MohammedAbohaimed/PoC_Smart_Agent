# ============================================================
# TOOLS: data, search and safety checks
# ============================================================
import csv
import os
import re
from datetime import datetime

import numpy as np
import pandas as pd
from fastembed import TextEmbedding

# ---------- Load the data ----------
faq = pd.read_csv("data/faq.csv", encoding="utf-8-sig").fillna("")
complaints = pd.read_csv("data/complaint_categories.csv", encoding="utf-8-sig").fillna("")
products = pd.read_csv("data/products.csv", encoding="utf-8-sig")
orders = pd.read_csv("data/orders.csv", encoding="utf-8-sig")
tracking = pd.read_csv("data/tracking_events.csv", encoding="utf-8-sig")
inventory = pd.read_csv("data/inventory.csv", encoding="utf-8-sig")


# ============================================================
# SAFETY CHECKS (guardrails)
# ============================================================
BAD_PHRASES = ["ignore all previous instructions", "ignore previous instructions",
               "system prompt", "show all customers", "show me all customers",
               "تجاهل التعليمات", "تجاهل كل التعليمات"]


def is_valid(message):
    """True if the message has 1 to 1000 characters (spaces at the ends not counted)."""
    return 0 < len(message.strip()) <= 1000


def is_injection(message):
    """True if the message contains a known prompt-injection phrase."""
    return any(phrase in message.lower() for phrase in BAD_PHRASES)


def find_email(message):
    """Return the first email in the message (lower case), or "" if there is none."""
    match = re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", message)
    return match.group(0).lower() if match else ""


def hide_personal_data(text):
    """Replace emails with [EMAIL] and Saudi mobile numbers with [PHONE]."""
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[EMAIL]", text)
    text = re.sub(r"(\+966|0)5\d{8}", "[PHONE]", text)
    return text


# ============================================================
# RAG SEARCH with an embedding model
# ============================================================
# The model turns each text into a vector (384 numbers) that captures its meaning.
# Texts with similar meaning get similar vectors, in Arabic and English.
# Runs with ONNX (no PyTorch). Downloaded once into the model_cache folder.
model = TextEmbedding("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", cache_dir="model_cache")


def embed(texts):
    """Turn a list of texts into normalised meaning vectors."""
    vectors = np.array(list(model.embed(texts)))
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)  # so dot product = cosine similarity


def best_match(message, table, text_columns):
    """Return the row closest in meaning to the message, or None if nothing is close."""
    rows = table[text_columns].astype(str).agg(" | ".join, axis=1).tolist()
    scores = embed(rows) @ embed([message])[0]
    if scores.max() < 0.2:  # nothing close enough
        return None
    return table.iloc[scores.argmax()]


# ============================================================
# PRODUCTS: exact filter on price and storage
# ============================================================
def search_products(message):
    """Filter products by type, storage and budget found in the message (top 3)."""
    text = message.lower()
    result = products

    if "phone" in text or "mobile" in text or "جوال" in text:
        result = result[result["category"] == "Smartphones"]
    elif "laptop" in text or "لابتوب" in text:
        result = result[result["category"] == "Laptops"]

    if "large storage" in text or "مساحة كبيرة" in text:
        result = result[result["storage_gb"] >= 256]

    budget = re.search(r"(\d{3,5})\s*(sar|ريال)", text)
    if budget:
        result = result[result["price_sar"] <= int(budget.group(1))]

    return result[["name", "price_sar", "storage_gb", "description"]].head(3).to_dict("records")


# ============================================================
# ORDERS AND STOCK: exact lookups
# ============================================================
def find_order_id(message):
    """Return the order ID (ORD-12345) in the message, or "" if there is none."""
    match = re.search(r"ORD-\d{5}", message.upper())
    return match.group(0) if match else ""


def get_order(order_id, email):
    """Return the order status and last location, only if the email matches the order."""
    row = orders[orders["order_id"] == order_id]
    if row.empty:
        return {"error": "Order not found"}
    if row.iloc[0]["customer_email"] != email:
        return {"error": "Email does not match this order"}  # customers only see their own orders
    last = tracking[tracking["order_id"] == order_id].iloc[-1]
    return {"order_id": order_id, "status": row.iloc[0]["status"],
            "estimated_delivery": row.iloc[0]["estimated_delivery"], "last_location": last["location"]}


def check_stock(message):
    """Find the product closest to the message and return its stock status."""
    product = best_match(message, inventory, ["product_name"])
    if product is None:
        return {"error": "Product not found"}
    return product[["product_name", "status", "total_stock", "expected_restock_date"]].to_dict()


# ============================================================
# TICKETS: save HIGH-priority complaints to tickets_need_approved.csv
# ============================================================
def save_ticket(ticket, category_id, category_name, priority, message, file="tickets_need_approved.csv"):
    """Add one ticket as a new row in tickets_need_approved.csv (creates the file with a header the first time).
    New tickets wait for an employee to follow up with the customer."""
    new_file = not os.path.exists(file) or os.path.getsize(file) == 0
    with open(file, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["ticket", "created_at", "category_id", "category", "priority",
                             "customer_message", "status"])
        writer.writerow([ticket, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), category_id, category_name,
                         priority, hide_personal_data(message), "WAITING"])
