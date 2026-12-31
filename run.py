from flask import Flask
from app.routes import main_bp


def create_app():
    app = Flask(__name__, template_folder="app/templates")
    app.secret_key = "audiometer-qc-secret-key"
    app.register_blueprint(main_bp)
    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)