const path = require("path");
const express = require("express");
const multer = require("multer");

const PY_URL = "http://127.0.0.1:5001";
const PORT = 3000;

const app = express();
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 5 * 1024 * 1024 },
});
app.use(express.static(path.join(__dirname, "public")));

async function callPython(pathname, options) {
  let r;
  try {
    r = await fetch(`${PY_URL}${pathname}`, options);
  } catch {
    return { status: 502, body: { error: "Không kết nối được dịch vụ model. Hãy chạy: python model_service.py" } };
  }
  try {
    return { status: r.status, body: await r.json() };
  } catch {
    return { status: 502, body: { error: "Dịch vụ model trả về dữ liệu không hợp lệ (xem terminal Python)" } };
  }
}

app.get("/api/models", async (req, res) => {
  const { status, body } = await callPython("/models");
  res.status(status).json(body);
});

app.post("/api/predict", upload.single("image"), async (req, res) => {
  if (!req.file) return res.status(400).json({ error: "Thiếu ảnh" });

  const fd = new FormData();
  fd.append(
    "image",
    new Blob([req.file.buffer], { type: req.file.mimetype }),
    "frame.jpg"
  );
  if (req.body.model) fd.append("model", req.body.model);

  const { status, body } = await callPython("/predict", { method: "POST", body: fd });
  res.status(status).json(body);
});

app.post(
  "/api/matrix-to-image",
  upload.single("matrix"),
  async (req, res) => {
    if (!req.file) {
      return res.status(400).json({
        error: "Bạn chưa chọn file ma trận."
      });
    }

    const form = new FormData();

    form.append(
      "matrix",
      new Blob(
        [req.file.buffer],
        { type: "application/octet-stream" }
      ),
      req.file.originalname
    );

    const { status, body } = await callPython(
      "/matrix-to-image",
      { method: "POST", body: form }
    );

    res.status(status).json(body);
  }
);

// Lỗi upload (ví dụ ảnh quá 5MB) trả về JSON thay vì HTML
app.use((err, req, res, next) => {
  if (err instanceof multer.MulterError) {
    return res.status(400).json({ error: "Ảnh quá lớn (tối đa 5MB)" });
  }
  console.error(err);
  res.status(500).json({ error: "Lỗi máy chủ" });
});

app.listen(PORT, () => console.log(`Chạy tại http://localhost:${PORT}`));