import React, { useEffect, useRef, useState } from "react";

const API_BASE = import.meta.env.VITE_API_BASE || "http://127.0.0.1:8000";

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail || `Request failed (${response.status})`);
  }
  return response;
}

export default function App() {
  const [mode, setMode] = useState("general");
  const [inputKind, setInputKind] = useState("single");
  const [windowing, setWindowing] = useState("percentile");
  const [file, setFile] = useState(null);
  const [datasetFiles, setDatasetFiles] = useState([]);
  const [datasetImages, setDatasetImages] = useState([]);
  const [datasetName, setDatasetName] = useState("");
  const [image, setImage] = useState(null);
  const [sliceIndex, setSliceIndex] = useState(0);
  const [tool, setTool] = useState("point"); // "point" | "box" | "brush" | "eraser"
  const [brushSize, setBrushSize] = useState(20);
  const [hasManualEdits, setHasManualEdits] = useState(false);
  const [textPrompt, setTextPrompt] = useState("");
  const [pointLabel, setPointLabel] = useState(1);
  const [points, setPoints] = useState([]);
  const [box, setBox] = useState(null);
  const [drawingBox, setDrawingBox] = useState(null);
  const [result, setResult] = useState(null);
  const [groundTruthFile, setGroundTruthFile] = useState(null);
  const [groundTruthLoaded, setGroundTruthLoaded] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [status, setStatus] = useState("Checking local model...");

  const stageRef = useRef(null);
  const dragStart = useRef(null);
  const drawCanvasRef = useRef(null);
  const isDrawingRef = useRef(false);
  const lastPointRef = useRef(null);

  // Undo/Redo history stacks
  const undoStack = useRef([]);
  const redoStack = useRef([]);
  const pushHistory = (extra = {}) => {
    if (!drawCanvasRef.current) return;
    const canvas = drawCanvasRef.current;
    const ctx = canvas.getContext("2d");
    const imgData = ctx.getImageData(0, 0, canvas.width, canvas.height);
    undoStack.current.push({ imgData, points: [...points], box: box, ...extra });
    redoStack.current = [];
  };
  const undo = () => {
    if (!undoStack.current.length) return;
    const last = undoStack.current.pop();
    if (drawCanvasRef.current) {
      const canvas = drawCanvasRef.current;
      const ctx = canvas.getContext("2d");
      const curImg = ctx.getImageData(0, 0, canvas.width, canvas.height);
      redoStack.current.push({ imgData: curImg, points: [...points], box: box });
      ctx.putImageData(last.imgData, 0, 0);
      setPoints(last.points || []);
      setBox(last.box || null);
      setHasManualEdits(true);
    }
  };
  const redo = () => {
    if (!redoStack.current.length) return;
    const next = redoStack.current.pop();
    if (drawCanvasRef.current) {
      const canvas = drawCanvasRef.current;
      const ctx = canvas.getContext("2d");
      const curImg = ctx.getImageData(0, 0, canvas.width, canvas.height);
      undoStack.current.push({ imgData: curImg, points: [...points], box: box });
      ctx.putImageData(next.imgData, 0, 0);
      setPoints(next.points || []);
      setBox(next.box || null);
      setHasManualEdits(true);
    }
  };

  useEffect(() => {
    request("/api/health")
      .then((response) => response.json())
      .then((health) => setStatus(
        health.checkpoint_found
          ? `SAM 2 ready · ${health.device.toUpperCase()}`
          : "Checkpoint not found",
      ))
      .catch(() => setStatus("Backend offline"));
  }, []);

  useEffect(() => {
    const handleKeyDown = (e) => {
      // Don't intercept if user is typing in an input
      if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        if (e.shiftKey) {
          e.preventDefault();
          redo();
        } else {
          e.preventDefault();
          undo();
        }
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
        e.preventDefault();
        redo();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [points, box]);

  const clearBrushCanvas = () => {
    if (!drawCanvasRef.current) return;
    const canvas = drawCanvasRef.current;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    setHasManualEdits(false);
  };

  const resetPrompts = () => {
    setPoints([]);
    setBox(null);
    setDrawingBox(null);
    setResult(null);
    clearBrushCanvas();
  };

  const addDatasetPrompts = (form, collectionId, index, imageFile) => {
    form.append("collection_id", collectionId);
    form.append("collection_name", datasetName || "image-dataset");
    form.append("item_index", String(index + 1));
    form.append("relative_path", imageFile.webkitRelativePath || imageFile.name);
  };

  const upload = async () => {
    if (inputKind === "single" && !file) return;
    if (inputKind === "dataset" && !datasetFiles.length) return;
    setBusy(true);
    setError("");
    clearBrushCanvas();
    try {
      if (inputKind === "single") {
        const form = new FormData();
        form.append("image", file);
        form.append("mode", mode);
        form.append("slice_index", String(sliceIndex));
        form.append("window", windowing);
        const response = await request("/api/images", { method: "POST", body: form });
        const uploaded = await response.json();
        setImage(uploaded);
        setDatasetImages([]);
      } else {
        const collectionId = crypto.randomUUID();
        const uploadedItems = [];
        const uploadErrors = [];
        for (let index = 0; index < datasetFiles.length; index += 1) {
          const item = datasetFiles[index];
          const form = new FormData();
          form.append("image", item);
          form.append("mode", mode);
          if (mode === "medical") {
            form.append("window", windowing);
            form.append("slice_index", String(sliceIndex));
          }
          addDatasetPrompts(form, collectionId, index, item);
          try {
            const response = await request("/api/images", { method: "POST", body: form });
            uploadedItems.push({ ...(await response.json()), relativePath: item.webkitRelativePath || item.name, state: "uploaded" });
          } catch (issue) {
            uploadErrors.push(`${item.webkitRelativePath || item.name}: ${issue.message}`);
          }
        }
        if (!uploadedItems.length) {
          throw new Error(`Could not load images:\n${uploadErrors.join("\n")}`);
        }
        setDatasetImages(uploadedItems);
        setImage(uploadedItems[0]);
      }
      resetPrompts();
      setGroundTruthFile(null);
      setGroundTruthLoaded(false);
    } catch (issue) {
      setError(issue.message);
    } finally {
      setBusy(false);
    }
  };

  const coordinatesAt = (event) => {
    const bounds = stageRef.current.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min(image.width, ((event.clientX - bounds.left) / bounds.width) * image.width)),
      y: Math.max(0, Math.min(image.height, ((event.clientY - bounds.top) / bounds.height) * image.height)),
    };
  };

  const startBox = (event) => {
    if (tool !== "box" || !image) return;
    event.preventDefault();
    stageRef.current.setPointerCapture(event.pointerId);
    dragStart.current = coordinatesAt(event);
    setDrawingBox({ x0: dragStart.current.x, y0: dragStart.current.y, x1: dragStart.current.x, y1: dragStart.current.y });
  };

  const moveBox = (event) => {
    if (!dragStart.current) return;
    const point = coordinatesAt(event);
    setDrawingBox({ x0: dragStart.current.x, y0: dragStart.current.y, x1: point.x, y1: point.y });
  };

  const finishBox = (event) => {
    if (!dragStart.current) return;
    pushHistory();
    const point = coordinatesAt(event);
    const start = dragStart.current;
    dragStart.current = null;
    setDrawingBox(null);
    if (Math.abs(point.x - start.x) < 3 || Math.abs(point.y - start.y) < 3) return;
    setBox([
      Math.min(start.x, point.x),
      Math.min(start.y, point.y),
      Math.max(start.x, point.x),
      Math.max(start.y, point.y),
    ]);
    setResult(null);
  };

  const addPoint = (event) => {
    if (tool !== "point" || !image) return;
    pushHistory();
    event.preventDefault();
    const point = coordinatesAt(event);
    setPoints((previous) => [...previous, { ...point, label: pointLabel }]);
    setResult(null);
  };

  // 🖌️ Manual Brush & Eraser Drawing Handlers
  const startDrawing = (event) => {
    if ((tool !== "brush" && tool !== "eraser") || !image || !drawCanvasRef.current) return;
    pushHistory();
    event.preventDefault();
    stageRef.current.setPointerCapture(event.pointerId);
    isDrawingRef.current = true;
    const pt = coordinatesAt(event);
    lastPointRef.current = pt;

    const canvas = drawCanvasRef.current;
    const ctx = canvas.getContext("2d");
    ctx.lineWidth = brushSize;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    if (tool === "brush") {
      ctx.globalCompositeOperation = "source-over";
      ctx.fillStyle = "rgba(30, 144, 255, 0.7)";
      ctx.strokeStyle = "rgba(30, 144, 255, 0.7)";
    } else {
      ctx.globalCompositeOperation = "destination-out";
    }

    ctx.beginPath();
    ctx.arc(pt.x, pt.y, brushSize / 2, 0, Math.PI * 2);
    ctx.fill();
    setHasManualEdits(true);
  };

  const draw = (event) => {
    if (!isDrawingRef.current || !drawCanvasRef.current || !lastPointRef.current) return;
    const pt = coordinatesAt(event);
    const canvas = drawCanvasRef.current;
    const ctx = canvas.getContext("2d");
    ctx.lineWidth = brushSize;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    if (tool === "brush") {
      ctx.globalCompositeOperation = "source-over";
      ctx.strokeStyle = "rgba(30, 144, 255, 0.7)";
    } else {
      ctx.globalCompositeOperation = "destination-out";
    }

    ctx.beginPath();
    ctx.moveTo(lastPointRef.current.x, lastPointRef.current.y);
    ctx.lineTo(pt.x, pt.y);
    ctx.stroke();
    lastPointRef.current = pt;
  };

  const stopDrawing = () => {
    if (!isDrawingRef.current) return;
    isDrawingRef.current = false;
    lastPointRef.current = null;
  };

  const loadAiMaskToCanvas = () => {
    if (!result || !drawCanvasRef.current || !image) return;
    const canvas = drawCanvasRef.current;
    const ctx = canvas.getContext("2d");
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.src = `${API_BASE}${result.mask_url}?v=${Date.now()}`;
    img.onload = () => {
      const tempCanvas = document.createElement("canvas");
      tempCanvas.width = canvas.width;
      tempCanvas.height = canvas.height;
      const tempCtx = tempCanvas.getContext("2d");
      tempCtx.drawImage(img, 0, 0, canvas.width, canvas.height);
      const imgData = tempCtx.getImageData(0, 0, canvas.width, canvas.height);
      const data = imgData.data;
      for (let i = 0; i < data.length; i += 4) {
        if (data[i] > 127) {
          data[i] = 30;
          data[i + 1] = 144;
          data[i + 2] = 255;
          data[i + 3] = 178;
        } else {
          data[i + 3] = 0;
        }
      }
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.putImageData(imgData, 0, 0);
      setHasManualEdits(true);
    };
  };

  const saveManualMask = async () => {
    if (!image || !drawCanvasRef.current) return;
    setBusy(true);
    setError("");
    try {
      const canvas = drawCanvasRef.current;
      const ctx = canvas.getContext("2d");
      const imgData = ctx.getImageData(0, 0, canvas.width, canvas.height);
      const data = imgData.data;

      const offscreen = document.createElement("canvas");
      offscreen.width = canvas.width;
      offscreen.height = canvas.height;
      const offCtx = offscreen.getContext("2d");
      offCtx.fillStyle = "black";
      offCtx.fillRect(0, 0, canvas.width, canvas.height);
      const binaryData = offCtx.getImageData(0, 0, canvas.width, canvas.height);

      for (let i = 0; i < data.length; i += 4) {
        if (data[i + 3] > 20) {
          binaryData.data[i] = 255;
          binaryData.data[i + 1] = 255;
          binaryData.data[i + 2] = 255;
          binaryData.data[i + 3] = 255;
        }
      }
      offCtx.putImageData(binaryData, 0, 0);

      offscreen.toBlob(async (blob) => {
        if (!blob) {
          setBusy(false);
          return;
        }
        try {
          const form = new FormData();
          form.append("file", blob, "manual_mask.png");
          const response = await request(`/api/images/${image.image_id}/manual-mask`, {
            method: "POST",
            body: form,
          });
          const savedResult = await response.json();
          setResult(savedResult);
          clearBrushCanvas();
        } catch (issue) {
          setError(issue.message);
        } finally {
          setBusy(false);
        }
      }, "image/png");
    } catch (issue) {
      setError(issue.message);
      setBusy(false);
    }
  };

  const segment = async () => {
    if (!image) return;
    setBusy(true);
    setError("");
    try {
      const response = await request(`/api/images/${image.image_id}/segment`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ points, box }),
      });
      const segmented = await response.json();
      setResult(segmented);
      setDatasetImages((previous) => previous.map((item) => item.image_id === image.image_id
        ? { ...item, state: "segmented", result: segmented }
        : item));
    } catch (issue) {
      setError(issue.message);
    } finally {
      setBusy(false);
    }
  };

  const segmentFromText = async () => {
    if (!image || !textPrompt.trim()) return;
    setBusy(true);
    setError("");
    try {
      const targets = inputKind === "dataset" && datasetImages.length ? datasetImages : [image];
      let completed = null;
      for (const target of targets) {
        setDatasetImages((previous) => previous.map((item) => item.image_id === target.image_id
          ? { ...item, state: "running" }
          : item));
        try {
          const response = await request(`/api/images/${target.image_id}/text-segment`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ prompt: textPrompt }),
          });
          const segmented = await response.json();
          setDatasetImages((previous) => previous.map((item) => item.image_id === target.image_id
            ? { ...item, state: "segmented", result: segmented }
            : item));
          if (target.image_id === image.image_id) completed = segmented;
        } catch (issue) {
          setDatasetImages((previous) => previous.map((item) => item.image_id === target.image_id
            ? { ...item, state: "failed", error: issue.message }
            : item));
          if (target.image_id === image.image_id) completed = null;
        }
      }
      setResult(completed);
    } catch (issue) {
      setError(issue.message);
    } finally {
      setBusy(false);
    }
  };

  const uploadGroundTruth = async () => {
    if (!groundTruthFile || !image) return;
    setBusy(true);
    setError("");
    try {
      const form = new FormData();
      form.append("file", groundTruthFile);
      const response = await request(`/api/images/${image.image_id}/ground-truth`, {
        method: "POST",
        body: form,
      });
      const evaluation = await response.json();
      setGroundTruthLoaded(true);
      setResult((previous) => previous ? { ...previous, metrics: evaluation.metrics } : previous);
    } catch (issue) {
      setError(issue.message);
    } finally {
      setBusy(false);
    }
  };

  const downloadMask = async () => {
    if (!result || !image) return;
    try {
      const response = await request(result.mask_url);
      const url = URL.createObjectURL(await response.blob());
      const link = document.createElement("a");
      link.href = url;
      link.download = `${image.filename.replace(/\.[^.]+$/, "")}_mask.png`;
      link.click();
      URL.revokeObjectURL(url);
    } catch (issue) {
      setError(issue.message);
    }
  };

  const handleModeChange = (nextMode) => {
    setMode(nextMode);
    if (nextMode === "medical") setInputKind("single");
    setFile(null);
    setDatasetFiles([]);
    setDatasetImages([]);
    setDatasetName("");
    setImage(null);
    setResult(null);
    clearBrushCanvas();
    setError("");
    setSliceIndex(0);
  };

  const selectDatasetImage = (imageId) => {
    const selected = datasetImages.find((item) => item.image_id === imageId);
    if (!selected) return;
    setImage(selected);
    setResult(selected.result || null);
    setPoints([]);
    setBox(null);
    setDrawingBox(null);
    clearBrushCanvas();
    setGroundTruthFile(null);
    setGroundTruthLoaded(false);
  };

  const handleDatasetSelection = (selectedFiles) => {
    const supportedFiles = Array.from(selectedFiles).filter((candidate) =>
      /\.(png|jpe?g|tiff?)$/i.test(candidate.name),
    );
    if (supportedFiles.length === 0) {
      setError("The selected folder does not contain any PNG, JPEG, or TIFF images.");
      setDatasetFiles([]);
      return;
    }
    if (supportedFiles.length > 500) {
      setError("A dataset can contain at most 500 images per batch.");
      setDatasetFiles([]);
      return;
    }
    setError("");
    setDatasetFiles(supportedFiles);
    const firstPath = supportedFiles[0].webkitRelativePath || "";
    setDatasetName(firstPath.split("/")[0] || "image-dataset");
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="#" aria-label="SAM 2 Studio home">
          <span className="brand-mark">S</span>
          <span>SAM 2 <b>Studio</b></span>
        </a>
        <div className="topbar-meta">
          <span className={`status-dot ${status.includes("ready") ? "online" : ""}`} />
          {status}
        </div>
      </header>

      <main className="workspace">
        <section className="intro">
          <div className="eyebrow">PROMPTABLE IMAGE SEGMENTATION</div>
          <h1>Make a selection.<br /><span>Let the model trace it or draw manually.</span></h1>
          <p>Use interactive AI prompts (Box/Point) or draw directly with the freehand Brush and Eraser.</p>
        </section>

        <section className="mode-tabs" aria-label="Image type">
          <button className={mode === "general" ? "active" : ""} onClick={() => handleModeChange("general")}>
            <span className="tab-icon">◈</span> General image
          </button>
          <button className={mode === "medical" ? "active" : ""} onClick={() => handleModeChange("medical")}>
            <span className="tab-icon">✳</span> Medical image <span className="monai-tag">MONAI</span>
          </button>
        </section>

        <div className="main-grid">
          <aside className="control-panel">
            <div className="panel-section">
              <div className="section-heading"><span className="step">01</span><h2>Choose an image</h2></div>
              <div className="input-kind-switch">
                <button className={inputKind === "single" ? "selected" : ""} onClick={() => {
                  setInputKind("single");
                  setDatasetFiles([]);
                  setDatasetImages([]);
                  setImage(null);
                  setResult(null);
                  clearBrushCanvas();
                }}>Single image</button>
                <button className={inputKind === "dataset" ? "selected" : ""} onClick={() => {
                  setInputKind("dataset");
                  setFile(null);
                  setDatasetFiles([]);
                  setDatasetImages([]);
                  setImage(null);
                  setResult(null);
                  clearBrushCanvas();
                }}>Image dataset</button>
              </div>
              <label className="upload-zone">
                <input
                  key={`${mode}-${inputKind}`}
                  type="file"
                  accept={mode === "medical" ? ".png,.jpg,.jpeg,.tif,.tiff,.nii,.nii.gz" : "image/*,.png,.jpg,.jpeg,.tif,.tiff"}
                  multiple={inputKind === "dataset"}
                  webkitdirectory={inputKind === "dataset" ? "true" : undefined}
                  onChange={(event) => {
                    if (inputKind === "dataset") {
                      handleDatasetSelection(event.target.files || []);
                    } else {
                      setFile(event.target.files?.[0] || null);
                    }
                    setSliceIndex(0);
                  }}
                />
                <span className="upload-icon">↑</span>
                <strong>{inputKind === "dataset"
                  ? datasetFiles.length ? `${datasetName} · ${datasetFiles.length} images` : "Choose an image folder"
                  : file ? file.name : "Browse files"}</strong>
                <small>{inputKind === "dataset"
                  ? "Folder upload · PNG, JPG, or TIFF · max 500 images"
                  : mode === "medical" ? "2D scans or NIfTI volumes · PNG, TIFF, NII" : "PNG, JPG, or TIFF · any 2D image"}</small>
              </label>
              {mode === "medical" && (
                <div className="medical-options">
                  <label className="field-label">Intensity normalization
                    <select value={windowing} onChange={(event) => setWindowing(event.target.value)}>
                      <option value="percentile">MRI / auto percentile</option>
                      <option value="ct-soft-tissue">CT · soft tissue</option>
                      <option value="ct-lung">CT · lung</option>
                    </select>
                  </label>
                  {file?.name.toLowerCase().endsWith(".nii") || file?.name.toLowerCase().endsWith(".nii.gz") ? (
                    <label className="field-label">Axial slice
                      <input type="number" min="0" value={sliceIndex} onChange={(event) => setSliceIndex(Math.max(0, Number(event.target.value)))} />
                    </label>
                  ) : null}
                </div>
              )}
              <button className="primary-button full-width" disabled={busy || (inputKind === "single" ? !file : !datasetFiles.length)} onClick={upload}>
                {busy ? "Working…" : inputKind === "dataset" ? `Load ${datasetFiles.length || ""} dataset images` : image ? "Load selected image" : "Load image"}
              </button>
              {inputKind === "dataset" && datasetImages.length > 0 && (
                <div className="dataset-picker">
                  <label className="field-label">Dataset image
                    <select value={image?.image_id || ""} onChange={(event) => selectDatasetImage(event.target.value)}>
                      {datasetImages.map((item) => (
                        <option value={item.image_id} key={item.image_id}>{item.relativePath} · {item.state}</option>
                      ))}
                    </select>
                  </label>
                  <span>{datasetImages.filter((item) => item.state === "segmented").length} / {datasetImages.length} segmented · saved automatically</span>
                </div>
              )}
            </div>

            <div className="panel-divider" />
            <div className="panel-section">
              <div className="section-heading"><span className="step">02</span><h2>Select tool & prompts</h2></div>
              {mode === "general" && (
                <div className="text-prompt">
                  <label className="field-label" htmlFor="text-prompt">Describe what to segment
                    <input
                      id="text-prompt"
                      type="text"
                      maxLength={200}
                      placeholder="e.g. red apple, ripe bananas"
                      value={textPrompt}
                      onChange={(event) => setTextPrompt(event.target.value)}
                      onKeyDown={(event) => {
                        if (event.key === "Enter" && image && textPrompt.trim() && !busy) segmentFromText();
                      }}
                    />
                  </label>
                  <button className="secondary-button full-width" disabled={!image || !textPrompt.trim() || busy} onClick={segmentFromText}>
                    {busy ? <><span className="spinner dark" /> Finding objects…</> : inputKind === "dataset" ? `✦ Find & segment ${datasetImages.length} images` : "✦ Find & segment"}
                  </button>
                  <p className="text-hint">Finds matching objects, then SAM 2 traces each mask.</p>
                </div>
              )}

              {/* 4-Tool Selector: Point, Box, Brush, Eraser */}
              <div className="tool-switch four-tools">
                <button className={tool === "point" ? "selected" : ""} onClick={() => setTool("point")}>＋ Point</button>
                <button className={tool === "box" ? "selected" : ""} onClick={() => setTool("box")}>□ Box</button>
                <button className={tool === "brush" ? "selected" : ""} onClick={() => setTool("brush")}>🖌 Brush</button>
                <button className={tool === "eraser" ? "selected" : ""} onClick={() => setTool("eraser")}>⌫ Eraser</button>
              </div>

              {tool === "point" && (
                <div className="point-kind">
                  <button className={pointLabel === 1 ? "chosen positive" : ""} onClick={() => setPointLabel(1)}><i className="positive-dot" /> Include</button>
                  <button className={pointLabel === 0 ? "chosen negative" : ""} onClick={() => setPointLabel(0)}><i className="negative-dot" /> Exclude</button>
                </div>
              )}

              {tool === "box" && (
                <p className="helper-text">Click and drag over the object to draw a bounding box.</p>
              )}

              {(tool === "brush" || tool === "eraser") && (
                <div className="brush-controls">
                  <div className="brush-size-row">
                    <span>{tool === "brush" ? "Brush width" : "Eraser width"}: <b>{brushSize}px</b></span>
                    <input
                      type="range"
                      min="4"
                      max="70"
                      value={brushSize}
                      onChange={(e) => setBrushSize(Number(e.target.value))}
                    />
                  </div>
                  <div className="brush-actions">
                    {result && (
                      <button
                        type="button"
                        className="secondary-button full-width brush-btn"
                        onClick={loadAiMaskToCanvas}
                        title="Load AI generated mask to manually paint or erase"
                      >
                        ⎘ Copy AI mask to brush
                      </button>
                    )}
                    <button
                      type="button"
                      className="secondary-button full-width brush-btn"
                      onClick={clearBrushCanvas}
                      disabled={!hasManualEdits}
                    >
                      ✕ Clear brush strokes
                    </button>
                    <div style={{ display: "flex", gap: "8px", width: "100%" }}>
                      <button
                        type="button"
                        className="secondary-button brush-btn"
                        style={{ flex: 1 }}
                        onClick={undo}
                        title="Undo (Ctrl+Z)"
                      >
                        ⟲ Undo
                      </button>
                      <button
                        type="button"
                        className="secondary-button brush-btn"
                        style={{ flex: 1 }}
                        onClick={redo}
                        title="Redo (Ctrl+Y)"
                      >
                        ↻ Redo
                      </button>
                    </div>
                    <button
                      type="button"
                      className="primary-button full-width brush-btn"
                      disabled={!image || busy || !hasManualEdits}
                      onClick={saveManualMask}
                    >
                      {busy ? <><span className="spinner" /> Saving…</> : "💾 Save manual mask"}
                    </button>
                  </div>
                </div>
              )}

              {(tool === "point" || tool === "box") && (
                <>
                  <div className="prompt-summary">
                    <span>{points.length} point{points.length === 1 ? "" : "s"}</span>
                    <span>{box ? "1 box" : "no box"}</span>
                    <button onClick={undo} title="Undo last prompt">⟲ Undo</button>
                    <button onClick={resetPrompts} disabled={!points.length && !box}>Clear</button>
                  </div>
                  <button className="primary-button full-width segment-button" disabled={!image || busy || (!points.length && !box)} onClick={segment}>
                    {busy ? <><span className="spinner" /> Segmenting…</> : "Generate AI mask"}
                  </button>
                </>
              )}
            </div>

            {mode === "medical" && image && (
              <>
                <div className="panel-divider" />
                <div className="panel-section">
                  <div className="section-heading"><span className="step">03</span><h2>Evaluate (optional)</h2></div>
                  <label className="field-label">Ground-truth mask
                    <input type="file" accept=".png,.tif,.tiff,.nii,.nii.gz" onChange={(event) => setGroundTruthFile(event.target.files?.[0] || null)} />
                  </label>
                  <button className="secondary-button full-width" disabled={!groundTruthFile || busy} onClick={uploadGroundTruth}>
                    {groundTruthLoaded ? "Update ground truth" : "Load ground truth"}
                  </button>
                </div>
              </>
            )}
          </aside>

          <section className="canvas-panel">
            <div className="canvas-toolbar">
              <div><span className="canvas-label">CANVAS</span><span className="image-name">{image ? image.filename : "Waiting for an image"}</span></div>
              {image && <span className="image-dimensions">{image.width} × {image.height}{image.slice_count > 1 ? ` · slice ${image.slice_index + 1}/${image.slice_count}` : ""}</span>}
            </div>
            <div className={`canvas-area ${image ? "" : "empty"} ${tool === "box" ? "box-tool" : ""} ${tool === "brush" ? "brush-tool" : ""} ${tool === "eraser" ? "eraser-tool" : ""}`}>
              {image ? (
                <div
                  className="image-stage"
                  ref={stageRef}
                  onPointerDown={(event) => {
                    if (tool === "box") startBox(event);
                    else if (tool === "point") addPoint(event);
                    else if (tool === "brush" || tool === "eraser") startDrawing(event);
                  }}
                  onPointerMove={(event) => {
                    if (tool === "box") moveBox(event);
                    else if (tool === "brush" || tool === "eraser") draw(event);
                  }}
                  onPointerUp={(event) => {
                    if (tool === "box") finishBox(event);
                    else if (tool === "brush" || tool === "eraser") stopDrawing(event);
                  }}
                >
                  <img className="source-image" src={`${API_BASE}${image.preview_url}`} alt="Selected image" draggable="false" />
                  {result && <img className="mask-overlay" src={`${API_BASE}${result.overlay_url}?v=${result.inference_seconds || Date.now()}`} alt="" draggable="false" />}
                  
                  {/* Freehand HTML5 Canvas Layer for Brush & Eraser */}
                  <canvas
                    ref={drawCanvasRef}
                    className="brush-canvas"
                    width={image.width}
                    height={image.height}
                  />

                  <svg className="prompt-layer" viewBox={`0 0 ${image.width} ${image.height}`} preserveAspectRatio="none">
                    {box && <rect className="prompt-box" x={box[0]} y={box[1]} width={box[2] - box[0]} height={box[3] - box[1]} />}
                    {drawingBox && <rect className="prompt-box drawing" x={Math.min(drawingBox.x0, drawingBox.x1)} y={Math.min(drawingBox.y0, drawingBox.y1)} width={Math.abs(drawingBox.x1 - drawingBox.x0)} height={Math.abs(drawingBox.y1 - drawingBox.y0)} />}
                    {result?.detections?.map((detection, index) => (
                      <g key={`detection-${index}`}>
                        <rect
                          className="detected-box"
                          x={detection.box[0]}
                          y={detection.box[1]}
                          width={detection.box[2] - detection.box[0]}
                          height={detection.box[3] - detection.box[1]}
                        />
                      </g>
                    ))}
                    {points.map((point, index) => (
                      <g key={`${index}-${point.x}-${point.y}`} className={point.label ? "point-positive" : "point-negative"}>
                        <circle cx={point.x} cy={point.y} r={Math.max(7, image.width / 110)} />
                        <text x={point.x} y={point.y} dy="0.35em">{point.label ? "+" : "−"}</text>
                      </g>
                    ))}
                  </svg>
                </div>
              ) : (
                <div className="empty-state">
                  <div className="empty-art"><span>◈</span><i /></div>
                  <h3>Your image appears here</h3>
                  <p>Choose an image, then click a point, draw a box, or paint with the brush.</p>
                </div>
              )}
            </div>
            {result && (
              <div className="result-section">
                {result.detections && (
                  <div className="detection-summary">
                    <strong>{result.detections.length} match{result.detections.length === 1 ? "" : "es"}</strong>
                    {result.detections.slice(0, 5).map((detection, index) => (
                      <span className="detection-chip" key={`${detection.label}-${index}`}>
                        {detection.label} · {(detection.score * 100).toFixed(0)}%
                      </span>
                    ))}
                    {result.detections.length > 5 && <span className="detection-chip">+{result.detections.length - 5} more</span>}
                  </div>
                )}
                <div className="result-bar">
                  <div className="result-stats">
                    <span>
                      <small>{result.method === "manual-brush" ? "MODE" : result.detections ? "AVG MASK SCORE" : "MODEL SCORE"}</small>
                      <strong>{result.method === "manual-brush" ? "Manual Brush" : `${(result.score * 100).toFixed(1)}%`}</strong>
                    </span>
                    <span>
                      <small>LATENCY</small>
                      <strong>{result.inference_seconds > 0 ? `${result.inference_seconds.toFixed(2)}s` : "Interactive"}</strong>
                    </span>
                    {result.metrics && <>
                      <span><small>DICE</small><strong>{(result.metrics.dice * 100).toFixed(1)}%</strong></span>
                      <span><small>IOU</small><strong>{(result.metrics.iou * 100).toFixed(1)}%</strong></span>
                    </>}
                  </div>
                  <button className="secondary-button download-button" onClick={downloadMask}>↓ Download mask</button>
                </div>
                {result.saved_to && <div className="saved-location">Saved to: <code>{result.saved_to}</code></div>}
              </div>
            )}
          </section>
        </div>
        <footer className="disclaimer">
          <span>ⓘ</span>
          {mode === "medical"
            ? "Research use only. SAM 2 masks and manual brush edits are suggestions and must be reviewed by a qualified professional; not for direct clinical diagnosis."
            : "Images are processed locally. Use AI prompts or manual brush to create ground-truth masks."}
        </footer>
        {error && <div className="error-toast" role="alert"><span>{error}</span><button onClick={() => setError("")}>×</button></div>}
      </main>
    </div>
  );
}
