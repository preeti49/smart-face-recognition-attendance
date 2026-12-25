"""Flask application factory and thin HTTP/REST controller layer.

All persistence, authentication, computer vision, and attendance business rules
live inside src/. This module handles only app wiring, request validation,
session checks, and HTTP/JSON response formatting.
"""

from dataclasses import asdict
from typing import Any, Optional

from flask import (
    Flask,
    Response,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

from config import Config
from src.attendance import AttendanceService
from src.authentication import AuthService, login_required
from src.camera import CameraManager
from src.database import DatabaseManager
from src.face_detection import FaceDetector
from src.face_encoding import FaceEncoder
from src.face_recognition import FaceRecognizer
from src.registration import RegistrationService, decode_base64_frame
from src.utils import setup_logging


def _build_services(
    app: Flask,
    detector: Optional[FaceDetector] = None,
    encoder: Optional[FaceEncoder] = None,
    camera: Optional[CameraManager] = None,
) -> dict[str, Any]:
    """Instantiate and wire all domain services for the application."""
    db = DatabaseManager(app.config["DATABASE_PATH"])
    db.initialize_schema()

    auth = AuthService(db)
    det = detector or FaceDetector(
        model_pack=app.config["MODEL_PACK_NAME"],
        models_dir=app.config["MODELS_DIR"],
        confidence_threshold=app.config["DETECTION_CONFIDENCE_THRESHOLD"],
        min_face_size_px=app.config["MIN_FACE_SIZE_PX"],
        det_size=app.config["DETECTION_INPUT_SIZE"],
        low_light_threshold=app.config["LOW_LIGHT_LUMA_THRESHOLD"],
    )
    enc = encoder or FaceEncoder(
        model_pack=app.config["MODEL_PACK_NAME"],
        models_dir=app.config["MODELS_DIR"],
        det_thresh=app.config["DETECTION_CONFIDENCE_THRESHOLD"],
        det_size=app.config["DETECTION_INPUT_SIZE"],
    )
    recognizer = FaceRecognizer(
        similarity_threshold=app.config["RECOGNITION_SIMILARITY_THRESHOLD"],
        embedding_dim=enc.embedding_dim,
    )
    recognizer.reload_from_db(db)

    registration = RegistrationService(
        db=db,
        detector=det,
        encoder=enc,
        recognizer=recognizer,
        required_samples=app.config["REGISTRATION_SAMPLE_COUNT"],
    )
    attendance = AttendanceService(db)
    cam = camera or CameraManager(
        camera_index=app.config["CAMERA_INDEX"],
        width=app.config["FRAME_WIDTH"],
        height=app.config["FRAME_HEIGHT"],
        fps=app.config["CAMERA_FPS"],
    )

    return {
        "db": db,
        "auth": auth,
        "detector": det,
        "encoder": enc,
        "recognizer": recognizer,
        "registration": registration,
        "attendance": attendance,
        "camera": cam,
    }


def create_app(
    config_object: type[Config] = Config,
    detector: Optional[FaceDetector] = None,
    encoder: Optional[FaceEncoder] = None,
    camera: Optional[CameraManager] = None,
) -> Flask:
    """Create and configure the Flask application instance."""
    app = Flask(
        __name__,
        template_folder=str(Config.TEMPLATES_DIR),
        static_folder=str(Config.STATIC_DIR),
    )
    app.config.from_object(config_object)

    logger = setup_logging(app.config["LOG_FILE"], app.config["LOG_LEVEL"])
    services = _build_services(app, detector=detector, encoder=encoder, camera=camera)
    app.extensions["services"] = services

    def svc(name: str) -> Any:
        return app.extensions["services"][name]

    @app.context_processor
    def inject_template_globals() -> dict[str, Any]:
        return {
            "admin_username": session.get("admin_username"),
            "model_pack": app.config["MODEL_PACK_NAME"],
            "recognition_threshold": svc("recognizer").similarity_threshold,
        }

    # ------------------------------------------------------------------
    # Authentication & First-Time Setup Routes
    # ------------------------------------------------------------------
    @app.route("/setup", methods=["GET", "POST"])
    def setup_admin() -> Any:
        if svc("db").count_admins() > 0:
            if request.method == "POST":
                return "Administrator account already configured.", 403
            return redirect(url_for("login"))

        if request.method == "POST":
            username = request.form.get("username", "")
            password = request.form.get("password", "")
            confirm = request.form.get("confirm_password", "")
            if password != confirm:
                flash("Passwords do not match.", "error")
                return render_template("setup.html"), 400
            try:
                admin_id = svc("auth").register_admin(username, password)
            except ValueError as exc:
                flash(str(exc), "error")
                return render_template("setup.html"), 400

            admin = svc("db").get_admin_by_id(admin_id)
            session.clear()
            session["admin_id"] = admin["id"]
            session["admin_username"] = admin["username"]
            logger.info("Initial administrator %r created via /setup.", admin["username"])
            flash("Administrator account created. Welcome!", "success")
            return redirect(url_for("dashboard"))

        return render_template("setup.html")

    @app.route("/login", methods=["GET", "POST"])
    def login() -> Any:
        if svc("db").count_admins() == 0:
            return redirect(url_for("setup_admin"))

        if "admin_id" in session:
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            username = request.form.get("username", "")
            password = request.form.get("password", "")
            admin = svc("auth").authenticate(username, password)
            if admin is None:
                logger.warning("Failed login attempt for username=%r", username.strip())
                flash("Invalid administrator username or password.", "error")
                return render_template("login.html"), 401

            session.clear()
            session["admin_id"] = admin["id"]
            session["admin_username"] = admin["username"]
            logger.info("Administrator %r signed in.", admin["username"])
            return redirect(url_for("dashboard"))

        return render_template("login.html")

    @app.route("/logout", methods=["POST"])
    @login_required
    def logout() -> Any:
        admin_name = session.get("admin_username")
        session.clear()
        logger.info("Administrator %r signed out.", admin_name)
        flash("You have been signed out.", "info")
        return redirect(url_for("login"))

    # ------------------------------------------------------------------
    # Page Views
    # ------------------------------------------------------------------
    @app.route("/")
    @login_required
    def root() -> Any:
        return redirect(url_for("dashboard"))

    @app.route("/dashboard")
    @login_required
    def dashboard() -> Any:
        summary = svc("attendance").get_dashboard_summary()
        return render_template(
            "dashboard.html",
            active_page="dashboard",
            summary=summary,
        )

    @app.route("/scanner")
    @login_required
    def live_recognition() -> Any:
        return render_template("index.html", active_page="scanner")

    @app.route("/register")
    @login_required
    def register_page() -> Any:
        users = svc("db").list_users()
        return render_template(
            "register.html",
            active_page="register",
            users=users,
            registration_samples=app.config["REGISTRATION_SAMPLE_COUNT"],
        )

    @app.route("/attendance")
    @login_required
    def attendance_page() -> Any:
        date_filter = (request.args.get("date") or "").strip()
        search_query = (request.args.get("q") or "").strip()
        records: list[dict[str, Any]] = []
        try:
            records = svc("attendance").get_history(
                date_filter=date_filter or None,
                search_query=search_query or None,
            )
        except ValueError as exc:
            flash(str(exc), "error")
            date_filter = ""
        return render_template(
            "attendance.html",
            active_page="attendance",
            records=records,
            date_filter=date_filter,
            search_query=search_query,
        )

    # ------------------------------------------------------------------
    # Server OpenCV MJPEG Stream
    # ------------------------------------------------------------------
    @app.route("/video_feed")
    @login_required
    def video_feed() -> Response:
        def generate_mjpeg():
            cam: CameraManager = svc("camera")
            recognizer: FaceRecognizer = svc("recognizer")
            detector_inst: FaceDetector = svc("detector")
            encoder_inst: FaceEncoder = svc("encoder")
            attendance_inst: AttendanceService = svc("attendance")

            try:
                while True:
                    ok, frame, err = cam.read_frame_safe()
                    if not ok or frame is None:
                        fallback = CameraManager.build_status_frame(err or "Camera offline")
                        jpeg = CameraManager.encode_jpeg(fallback)
                        yield (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                        )
                        break

                    matches, meta = recognizer.recognize_frame(
                        frame, detector_inst, encoder_inst
                    )
                    attendance_inst.mark_frame_results(matches)

                    faces = [f for f, _ in matches]
                    labels = [f"{r.label} ({r.similarity:.2f})" for _, r in matches]
                    colors = [
                        (34, 197, 94) if r.matched else (68, 68, 239)
                        for _, r in matches
                    ]
                    annotated = FaceDetector.annotate_frame(
                        frame,
                        faces,
                        labels=labels,
                        colors=colors,
                        low_light_enhanced=meta.get("low_light_enhanced", False),
                    )
                    jpeg = CameraManager.encode_jpeg(annotated)
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                    )
            finally:
                cam.release()

        return Response(
            generate_mjpeg(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    # ------------------------------------------------------------------
    # REST APIs
    # ------------------------------------------------------------------
    @app.route("/api/health", methods=["GET"])
    def api_health() -> Any:
        return jsonify({"status": "ok"}), 200

    @app.route("/api/recognize", methods=["POST"])
    @login_required
    def api_recognize() -> Any:
        payload = request.get_json(silent=True) or {}
        image_b64 = payload.get("image")
        mark_attendance = bool(payload.get("mark_attendance", True))

        try:
            frame = decode_base64_frame(image_b64)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        matches, meta = svc("recognizer").recognize_frame(
            frame, svc("detector"), svc("encoder")
        )
        events = (
            svc("attendance").mark_frame_results(matches)
            if mark_attendance
            else [None] * len(matches)
        )

        detections_payload = []
        for (face, res), event in zip(matches, events):
            detections_payload.append(
                {
                    "bbox": list(face.bbox),
                    "confidence": round(face.confidence, 4),
                    "matched": res.matched,
                    "label": res.label,
                    "user_code": res.user_code,
                    "full_name": res.full_name,
                    "similarity": res.similarity,
                    "attendance_status": event.status if event else "preview",
                    "check_in_time": event.check_in_time if event else None,
                    "message": event.message if event else None,
                }
            )

        return jsonify({"detections": detections_payload, "metadata": meta}), 200

    @app.route("/api/users", methods=["GET"])
    @login_required
    def api_list_users() -> Any:
        return jsonify({"users": svc("db").list_users()}), 200

    @app.route("/api/users/register", methods=["POST"])
    @login_required
    def api_register_user() -> Any:
        payload = request.get_json(silent=True) or {}
        raw_frames = payload.get("frames") or []
        if not isinstance(raw_frames, list):
            return jsonify({"error": "'frames' must be a list of base64 images."}), 400

        try:
            decoded_frames = [decode_base64_frame(item) for item in raw_frames]
            outcome = svc("registration").register_from_frames(
                user_code=payload.get("user_code", ""),
                full_name=payload.get("full_name", ""),
                frames=decoded_frames,
                consent_given=bool(payload.get("consent_given", False)),
                department=payload.get("department"),
                email=payload.get("email"),
            )
            logger.info("Registered user %s (%s).", outcome.user_code, outcome.full_name)
            return jsonify({"user": asdict(outcome)}), 201
        except ValueError as exc:
            status_code = 409 if "already registered" in str(exc).lower() else 400
            return jsonify({"error": str(exc)}), status_code

    @app.route("/api/users/<user_code>", methods=["DELETE"])
    @login_required
    def api_delete_user(user_code: str) -> Any:
        try:
            deleted = svc("registration").delete_user(user_code)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        if not deleted:
            return jsonify({"error": f"User '{user_code}' not found."}), 404
        logger.info("Deleted user %s and associated biometric data.", user_code)
        return jsonify({"deleted": True, "user_code": user_code.upper()}), 200

    @app.route("/api/attendance", methods=["GET"])
    @login_required
    def api_attendance_history() -> Any:
        date_filter = request.args.get("date")
        search_query = request.args.get("q")
        try:
            records = svc("attendance").get_history(
                date_filter=date_filter,
                search_query=search_query,
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"records": records, "count": len(records)}), 200

    @app.route("/api/attendance/export", methods=["GET"])
    @login_required
    def export_attendance_csv() -> Any:
        date_filter = request.args.get("date")
        search_query = request.args.get("q")
        try:
            csv_text = svc("attendance").export_csv(
                date_filter=date_filter,
                search_query=search_query,
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        return Response(
            csv_text,
            mimetype="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": "attachment; filename=attendance_report.csv"
            },
        )

    @app.route("/api/dashboard", methods=["GET"])
    @login_required
    def api_dashboard() -> Any:
        return jsonify(svc("attendance").get_dashboard_summary()), 200

    @app.route("/api/settings/threshold", methods=["POST"])
    @login_required
    def api_update_threshold() -> Any:
        payload = request.get_json(silent=True) or {}
        raw_threshold = payload.get("threshold")
        if raw_threshold is None or isinstance(raw_threshold, bool):
            return jsonify({"error": "Numeric threshold value is required."}), 400
        try:
            svc("recognizer").set_threshold(float(raw_threshold))
        except (TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400
        updated = svc("recognizer").similarity_threshold
        logger.info("Recognition threshold updated to %.2f.", updated)
        return jsonify({"threshold": updated}), 200

    # ------------------------------------------------------------------
    # Error Handlers
    # ------------------------------------------------------------------
    @app.errorhandler(404)
    def handle_not_found(err: Any) -> Any:
        if request.path.startswith("/api/"):
            return jsonify({"error": "Endpoint not found."}), 404
        return "Page not found.", 404

    @app.errorhandler(413)
    def handle_payload_too_large(err: Any) -> Any:
        if request.path.startswith("/api/"):
            return jsonify({"error": "Request payload exceeds 4 MB limit."}), 413
        return "Uploaded payload is too large.", 413

    @app.errorhandler(500)
    def handle_internal_error(err: Any) -> Any:
        logger.exception("Unhandled application error: %s", err)
        if request.path.startswith("/api/"):
            return jsonify({"error": "Internal server error."}), 500
        return "An unexpected server error occurred.", 500

    return app


if __name__ == "__main__":
    application = create_app(Config)
    application.run(host="127.0.0.1", port=5000, debug=False)
