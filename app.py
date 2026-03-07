from flask import Flask, render_template, request
from predict import predict_image
import os

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/", methods=["GET","POST"])
def index():

    if request.method == "POST":

        file = request.files["image"]

        path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(path)

        label, confidence = predict_image(path)

        return render_template(
            "result.html",
            label=label,
            confidence=round(confidence*100,2),
            image=path
        )

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)