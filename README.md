# ShopSense-AI

Mini Project 2: AI-Powered Product Recommendation Engine

This project demonstrates a basic recommendation engine for marketing and sales use cases.

## Tech Stack

- Python
- Flask
- Pandas
- Scikit-learn

## What It Does

- Reads product catalog data and customer browsing/purchase events
- Builds a simple content-based recommendation model
- Recommends products a customer is likely to like based on past activity
- Falls back to popular products when there is not enough history
- Displays product images directly from public Wikimedia Commons URLs

## Project Structure

- `app.py` - Flask web application
- `recommender.py` - recommendation engine logic
- `data/` - sample catalog and customer activity data
- `templates/` - HTML templates for the UI
- `static/` - CSS styling

## How to Run

1. Create a virtual environment if needed.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start the app:

```bash
python app.py
```

4. Open `http://127.0.0.1:5000` in your browser.

## Recommendation Logic

The engine uses:

- TF-IDF features from product category, brand, and description
- Weighted customer profiles from browsing and purchase events
- Cosine similarity to score products
- Popularity fallback for cold-start users

## Notes

This is a mini project designed for a basic ML workflow. The dataset is intentionally small and synthetic, while product images are pulled from public Wikimedia Commons links.
