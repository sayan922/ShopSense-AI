from flask import Flask, jsonify, render_template, request

from recommender import RecommendationEngine


app = Flask(__name__)
engine = RecommendationEngine()


@app.route("/")
def index():
    return render_template(
        "index.html",
        customers=engine.customer_ids,
        stats=engine.stats,
    )


@app.route("/recommend", methods=["POST"])
def recommend():
    customer_id = request.form.get("customer_id", "").strip()
    try:
        limit = int(request.form.get("limit", 5))
    except ValueError:
        limit = 5

    if not customer_id:
        return render_template(
            "index.html",
            customers=engine.customer_ids,
            stats=engine.stats,
            error="Please choose a customer ID.",
        )

    recommendations = engine.recommend_for_customer(customer_id, top_n=limit)
    history = engine.get_customer_history(customer_id)

    return render_template(
        "recommendations.html",
        customer_id=customer_id,
        recommendations=recommendations,
        history=history,
        stats=engine.stats,
    )


@app.route("/api/recommendations/<customer_id>")
def api_recommendations(customer_id):
    limit = request.args.get("limit", default=5, type=int)
    return jsonify(
        customer_id=customer_id,
        recommendations=engine.recommend_for_customer(customer_id, top_n=limit),
    )


if __name__ == "__main__":
    app.run(debug=True)
