
from pathlib import Path
from urllib.request import Request, urlopen

urls = [
    "https://huggingface.co/opencv/face_detection_yunet/resolve/main/"
    "face_detection_yunet_2023mar.onnx?download=true",
    "https://github.com/opencv/opencv_zoo/raw/refs/heads/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
]

destination = Path(__file__).with_name(
    "face_detection_yunet_2023mar.onnx"
)

last_error = None

for url in urls:
    try:
        request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(request, timeout=120) as response:
            data = response.read()

        if len(data) < 200000:
            raise RuntimeError("Downloaded model too small")

        destination.write_bytes(data)
        print("YuNet model downloaded successfully.")
        break
    except Exception as exc:
        last_error = exc
        print(exc)
else:
    raise SystemExit(f"YuNet model download failed: {last_error}")
