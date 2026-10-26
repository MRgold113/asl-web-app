const path = require("path");
const express = require("express");
const multer = require("multer");

const PY_URL = "http://127.0.0.1:5000";

const app = express();
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 5 * 1024 * 1024 },
});
app.use(express.static(path.join(__dirname, "public")));

app.get("/api/models", async (req, res) => {
  try {
    const r = await fetch(`${PY_URL}/models`);
    res.json(await r.json());
  } catch {
    res.status(502).json({ error: "Không kết nối được dịch vụ model (Python)" });
  }
});

app.post("/api/predict", upload.single("image"), async (req, res) => {
  if (!req.file) return res.status(400).json({ error: "Thiếu ảnh" });
  try {
    const fd = new FormData();
    fd.append(
      "image",
      new Blob([req.file.buffer], { type: req.file.mimetype }),
      "frame.jpg"
    );
    if (req.body.model) fd.append("model", req.body.model);

    const r = await fetch(`${PY_URL}/predict`, { method: "POST", body: fd });
    res.status(r.status).json(await r.json());
  } catch {
    res.status(502).json({ error: "Không kết nối được dịch vụ model (Python)" });
  }
});

app.listen(3000, () => console.log("Chạy tại http://localhost:3000"));