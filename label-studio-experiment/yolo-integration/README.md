# YOLO11 Pretrained Object Detection Backend for Label Studio (FastAPI)

This directory contains a local Machine Learning (ML) Backend for **Label Studio** powered by a pretrained **Ultralytics YOLO11n** model and served using **FastAPI** + **Uvicorn** (with optional WSGI support).

It automatically generates pre-annotations (bounding boxes and labels) for images uploaded to your Label Studio project.

---

## Features

- **FastAPI + Uvicorn Architecture**: Modern, high-performance asynchronous REST API supporting Label Studio's ML protocol endpoints (`/health`, `/setup`, `/predict`, `/webhook`, `/is_training`).
- **Pretrained YOLO11n Inference**: Uses official `yolo11n.pt` weights for zero-shot object detection. No model training or fine-tuning is performed.
- **Label Studio ML Backend SDK**: Inherits from `LabelStudioMLBase` to handle Label Studio label config parsing and task management.
- **Class Filtering & Mapping**: Maps COCO object classes to your project's labels:
  - `person` &rarr; `Person`
  - `bicycle` &rarr; `Bicycle`
  - `car` &rarr; `Car`
  - `dog` &rarr; `Dog`
  *(All other detected classes, such as handbags or furniture, are safely filtered out).*
- **Percentage Coordinate Conversion**: Automatically converts YOLO absolute pixel bounding boxes (`xyxy`) into Label Studio percentage-based bounding box coordinates (`x`, `y`, `width`, `height` in 0–100% scale).
- **Flexible Image Resolution**: Resolves task images whether uploaded via Label Studio's web UI (`/data/upload/...`), referenced from local folders (`images/`), or downloaded via API.
- **Runs Locally on Port 9090**: Ready to connect directly to Label Studio running at `http://localhost:8081`.

---

## File Structure

```
label-studio-experiment/yolo-integration/
├── server.py           # FastAPI server application with Uvicorn runner
├── model.py            # Custom LabelStudioMLBase model class with YOLO11n inference
├── _wsgi.py            # Optional WSGI server entrypoint
├── config.json         # Configuration settings (model path, confidence threshold)
├── yolo11n.pt          # Pretrained YOLO11n model weights (5.4 MB)
├── requirements.txt    # Python dependencies for FastAPI and ML backend
├── test_backend.py     # End-to-end verification test suite
└── README.md           # Setup and execution guide
```

---

## Windows Setup Instructions

### 1. Activate the Virtual Environment

Open **PowerShell** or Command Prompt and navigate to the `label-studio-experiment` folder:

```powershell
cd c:\Users\Tejal\CDAC\annotation-experiments\label-studio-experiment
.\.venv\Scripts\Activate.ps1
```

*(If PowerShell execution policy prevents running scripts, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first).*

### 2. Verify Dependencies

The necessary dependencies (`fastapi`, `uvicorn`, `ultralytics`, `label-studio-ml`, `torch`, `torchvision`, `pillow`, `requests`) are installed in `.venv`. To re-install or check them anytime:

```powershell
pip install -r yolo-integration\requirements.txt
```

### 3. Run the Verification Tests

You can run the automated test suite to verify model loading, XML parsing, coordinate calculation, class filtering, and FastAPI endpoints:

```powershell
python yolo-integration\test_backend.py
```

All integration tests will pass and display `ALL FASTAPI INTEGRATION TESTS PASSED SUCCESSFULLY!`.

---

## Starting the FastAPI Server

Start the FastAPI backend locally on port **9090**:

```powershell
python yolo-integration\server.py --port 9090
```

*Or alternatively using Uvicorn directly:*
```powershell
cd yolo-integration
uvicorn server:app --host 0.0.0.0 --port 9090
```

You will see:
```text
========================================================
 Starting YOLO11 FastAPI Backend on http://0.0.0.0:9090
 Ready to connect with Label Studio (http://localhost:8081)
========================================================

INFO:     Started server process
INFO:     Waiting for application startup.
INFO:     Initializing YOLO11n model on FastAPI startup...
INFO:     Loading pretrained YOLO weights from: ...\yolo11n.pt
INFO:     YOLO11n model initialized successfully.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:9090 (Press CTRL+C to quit)
```

You can test that the FastAPI server is running in another PowerShell window:
```powershell
curl.exe http://localhost:9090/health
```
Response:
```json
{"status":"UP","model_dir":"...","v2":false}
```

Interactive OpenAPI documentation is also automatically available at:
- Swagger UI: **`http://localhost:9090/docs`**
- ReDoc: **`http://localhost:9090/redoc`**

---

## Connecting to Label Studio

1. Open your browser and navigate to Label Studio at **`http://localhost:8081`**.
2. Open your project.
3. Ensure your **Labeling Interface** configuration matches:
   ```xml
   <View>
     <Image name="image" value="$image"/>
     <RectangleLabels name="label" toName="image">
       <Label value="Dog" background="#FF0000"/>
       <Label value="Person" background="#00FF00"/>
       <Label value="Car" background="#0000FF"/>
       <Label value="Bicycle" background="#FFA500"/>
     </RectangleLabels>
   </View>
   ```
4. In your project, go to **Settings** &rarr; **Machine Learning**.
5. Click **Add Model**:
   - **Title**: `YOLO11 FastAPI Detector`
   - **URL**: `http://localhost:9090`
   - Enable toggle: **"Retrieve predictions when loading a task"**
6. Click **Validate and Save**.
   - Label Studio will send a `/setup` handshake to FastAPI and show status `CONNECTED`.

---

## How Predictions Work

1. **Triggering Predictions**: When viewing a task in Label Studio, the web application sends task metadata to `http://localhost:9090/predict`.
2. **Inference**: `YOLO11Model` loads the image, executes zero-shot YOLO11n inference, and identifies detected bounding boxes.
3. **Filtering & Mapping**:
   - Only classes matching `person`, `bicycle`, `car`, or `dog` are kept.
   - Labels are formatted to match Label Studio labels (`Person`, `Bicycle`, `Car`, `Dog`).
4. **Coordinate Normalization**:
   $$\text{x} = \frac{x_1}{\text{orig\_width}} \times 100\%$$
   $$\text{y} = \frac{y_1}{\text{orig\_height}} \times 100\%$$
   $$\text{width} = \frac{x_2 - x_1}{\text{orig\_width}} \times 100\%$$
   $$\text{height} = \frac{y_2 - y_1}{\text{orig\_height}} \times 100\%$$
5. **Pre-Annotation Display**: The predicted bounding boxes appear directly on your Label Studio labeling canvas, ready for human annotators to accept or adjust.



Easy steps: 

Starting Label Studio and YOLO11n Backend

To run the complete setup, two separate PowerShell terminals are required. One terminal runs the Label Studio application, and the other runs the YOLO11n backend server.

Terminal 1: Start Label Studio

Open a new PowerShell window and execute the following commands:

PowerShell
cd C:\Users\Tejal\CDAC\annotation-experiments
 
.\label-studio-experiment\.venv\Scripts\activate
 
$env:ML_BLOCK_LOCAL_IP="false"
 
label-studio start --port 8081

Wait until the following message appears:

Plain Text
Starting development server at http://localhost:8081/

This confirms that Label Studio is running successfully on port 8081.

Terminal 2: Start YOLO11n Backend Server

Open a second PowerShell window and execute the following commands:

PowerShell
cd C:\Users\Tejal\CDAC\annotation-experiments
 
.\label-studio-experiment\.venv\Scripts\activate
 
python label-studio-experiment\yolo-integration\server.py --port 9090
 

Wait until the following message appears:

Plain Text
Uvicorn running on http://0.0.0.0:9090

This confirms that the YOLO11n inference backend is running successfully on port 9090.

Connecting YOLO11n with Label Studio

After both services are running:

Open Label Studio in a web browser:
Plain Text
http://localhost:8081
Open the project settings.
Navigate to Settings → Model → Add Model.
Enter the backend URL:
Plain Text
http://localhost:9090
Click Validate.
Click Save.

If the configuration is correct, Label Studio displays the model status as Connected.

Important Note

Both PowerShell terminals must remain running while using AI-assisted annotation.

Terminal 1 runs the Label Studio application.
Terminal 2 runs the YOLO11n backend server.


Terminal 3 :

 python label-studio-experiment\yolo-integration\push_predictions.py

Experiment about yolo 11? 


Initially, I selected YOLO11n because my main objective was to understand and test the integration of an object-detection model with Label Studio. I wanted to verify whether the model could generate automatic bounding-box predictions and whether those predictions could be reviewed and corrected by a human annotator.

YOLO11n served as a baseline for testing this workflow. I understand that YOLO26 is the newer version, so my next step would be to integrate YOLO26n and compare both models on the same dataset based on detection accuracy, inference time, and prediction quality."