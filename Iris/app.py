from flask import Flask, request, render_template, jsonify
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

app = Flask(__name__)

# --- Load dữ liệu ---
CSV_PATH = "Iris.csv"  # đặt file này cùng folder với app.py
df = pd.read_csv(CSV_PATH)

feature_names = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
X = df[feature_names].to_numpy(dtype=float)
y = df["Species"].to_numpy()

# --- Train KNN cho trường hợp nhập đủ 4 tham số ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
acc = accuracy_score(y_test, knn.predict(X_test))
print(f"✅ KNN accuracy: {acc:.3f}")

def nearest_by_partial(values):
    """
    values: list length 4 chứa float hoặc None
    Trả về (species, nearest_vector(list), distance)
    """
    mask = [v is not None for v in values]
    if not any(mask):
        return None

    idx = [i for i, m in enumerate(mask) if m]
    query = np.array([values[i] for i in idx], dtype=float)
    subX = X[:, idx]
    dists = np.linalg.norm(subX - query, axis=1)
    nearest = int(np.argmin(dists))
    return y[nearest], X[nearest].tolist(), float(dists[nearest])

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", accuracy=f"{acc:.3f}")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Chấp nhận cả JSON và Form-Data
        if request.is_json:
            payload = request.get_json(silent=True) or {}
            # Ưu tiên mảng 'values' nếu có, nếu không thì lấy từng key
            raw_vals = payload.get("values", [
                payload.get("sepal_length"),
                payload.get("sepal_width"),
                payload.get("petal_length"),
                payload.get("petal_width"),
            ])
        else:
            raw_vals = [
                request.form.get("sepal_length"),
                request.form.get("sepal_width"),
                request.form.get("petal_length"),
                request.form.get("petal_width"),
            ]

        # Chuẩn hoá sang [float hoặc None]
        vals, provided = [], 0
        for v in raw_vals:
            if v is None or (isinstance(v, str) and v.strip() == ""):
                vals.append(None)
            else:
                vals.append(float(v))
                provided += 1

        if provided == 0:
            return jsonify({"error": "Vui lòng nhập ít nhất 1 tham số."}), 400

        # < 4 tham số -> nearest neighbor theo các chiều đã nhập
        if provided < 4:
            res = nearest_by_partial(vals)
            if not res:
                return jsonify({"error": "Không có tham số hợp lệ."}), 400
            species, neighbor_vec, dist = res
            return jsonify({
                "species": species,
                "method": "nearest_neighbor_partial",
                "used_dimensions": provided,
                "distance": round(dist, 4)
            })

        # đủ 4 tham số -> dùng KNN
        species = knn.predict([[vals[0], vals[1], vals[2], vals[3]]])[0]
        return jsonify({
            "species": species,
            "method": "knn",
            "knn_accuracy": round(acc, 3)
        })

    except ValueError:
        return jsonify({"error": "Giá trị nhập phải là số (dùng dấu chấm cho số thập phân)."}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    # Truy cập: http://127.0.0.1:5000
    app.run(debug=True)
