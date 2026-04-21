"""Output handlers: display window, file writer, web MJPEG stream, or no-op."""

import queue
import threading

import cv2


class Streamer:
    def __init__(self, cfg: dict):
        self._mode = cfg.get("mode", "web")
        self._writer = None
        self._server_thread = None

        if self._mode == "file":
            self._path = cfg.get("file_path", "output/recording.mp4")
            self._writer = None  # lazy-init on first frame (need frame size)

        elif self._mode == "web":
            port = cfg.get("web_port", 8080)
            self._frame_queue = queue.Queue(maxsize=2)
            self._server_thread = threading.Thread(
                target=self._run_server, args=(port,), daemon=True
            )
            self._server_thread.start()
            print(f"Web stream: http://0.0.0.0:{port}/")

    def write(self, frame) -> bool:
        if self._mode == "display":
            cv2.imshow("YOLOv8 TRT", frame)
            return cv2.waitKey(1) & 0xFF != ord("q")

        elif self._mode == "file":
            if self._writer is None or not self._writer.isOpened():
                h, w = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                self._writer = cv2.VideoWriter(self._path, fourcc, 30, (w, h))
            self._writer.write(frame)

        elif self._mode == "web":
            try:
                self._frame_queue.put_nowait(frame.copy())
            except queue.Full:
                pass

        return True

    def _run_server(self, port: int):
        from flask import Flask, Response
        app = Flask(__name__)

        def generate():
            while True:
                frame = self._frame_queue.get()
                _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" +
                    jpeg.tobytes() +
                    b"\r\n"
                )

        @app.route("/")
        def index():
            return (
                "<html><body style='background:#000;margin:0'>"
                "<img src='/stream' style='width:100%'>"
                "</body></html>"
            )

        @app.route("/stream")
        def stream():
            return Response(
                generate(),
                mimetype="multipart/x-mixed-replace; boundary=frame"
            )

        app.run(host="0.0.0.0", port=port, threaded=True)

    def release(self):
        if self._writer is not None:
            self._writer.release()
        cv2.destroyAllWindows()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.release()
