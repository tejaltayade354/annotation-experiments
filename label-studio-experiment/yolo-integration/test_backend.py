"""
Verification test script for YOLO11 Label Studio FastAPI ML Backend.
Tests:
1. Pretrained model loading (yolo11n.pt)
2. Label Studio XML configuration parsing (tags and labels)
3. Object detection on real project images
4. Class mapping (person, bicycle, car, dog)
5. Bounding box pixel -> percentage coordinate conversion (0 - 100)
6. FastAPI REST API endpoints (/health, /setup, /predict)
"""

import os
import sys
import json
from pathlib import Path

# Ensure yolo-integration directory is on path
current_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(current_dir))

from model import YOLO11Model
import server


def test_integration():
    print("=" * 65)
    print("   Testing YOLO11 Label Studio FastAPI ML Backend Integration   ")
    print("=" * 65)

    # -------------------------------------------------------------
    # Test 1: Configuration & Model Loading
    # -------------------------------------------------------------
    xml_config = """<View>
      <Image name="image" value="$image"/>
      <RectangleLabels name="label" toName="image">
        <Label value="Dog"/>
        <Label value="Person"/>
        <Label value="Car"/>
        <Label value="Bicycle"/>
      </RectangleLabels>
    </View>"""

    model_weights = current_dir / "yolo11n.pt"
    assert model_weights.exists(), f"Model weights not found at: {model_weights}"
    print(f"\n[PASS] Model weights found at: {model_weights}")

    model = YOLO11Model(label_config=xml_config, model_path=str(model_weights))
    assert model.from_name == "label", f"Expected from_name 'label', got '{model.from_name}'"
    assert model.to_name == "image", f"Expected to_name 'image', got '{model.to_name}'"
    assert model.value == "image", f"Expected value 'image', got '{model.value}'"
    assert "person" in model.target_classes
    assert model.target_classes["person"] == "Person"
    assert model.target_classes["dog"] == "Dog"
    assert model.target_classes["car"] == "Car"
    assert model.target_classes["bicycle"] == "Bicycle"
    print("[PASS] XML Label configuration parsed correctly:")
    print(f"       from_name: {model.from_name}")
    print(f"       to_name:   {model.to_name}")
    print(f"       value:     {model.value}")
    print(f"       classes:   {model.target_classes}")

    # -------------------------------------------------------------
    # Test 2: Inference with Real Project Export Tasks
    # -------------------------------------------------------------
    export_path = current_dir.parent / "exports" / "project-2-at-2026-11-02-12-14-bb764193.json"
    assert export_path.exists(), f"Export file not found: {export_path}"

    with open(export_path, "r", encoding="utf-8") as f:
        export_tasks = json.load(f)

    print(f"\n[PASS] Loaded {len(export_tasks)} tasks from Label Studio export.")

    predictions = model.predict(export_tasks)
    assert len(predictions) == len(export_tasks), "Prediction count mismatch!"

    for idx, (task, pred) in enumerate(zip(export_tasks, predictions), 1):
        image_uri = task.get("data", {}).get("image", "unknown")
        results = pred.get("result", [])
        score = pred.get("score", 0.0)
        print(f"\n--- Task {idx} (Image: {Path(image_uri).name}) ---")
        print(f"  Overall Confidence Score: {score:.3f}")
        print(f"  Detected Target Objects: {len(results)}")

        assert isinstance(results, list)
        for r in results:
            assert r["from_name"] == "label"
            assert r["to_name"] == "image"
            assert r["type"] == "rectanglelabels"

            val = r["value"]
            label = val["rectanglelabels"][0]
            assert label in ["Dog", "Person", "Car", "Bicycle"], f"Unexpected label: {label}"

            # Validate coordinate boundaries (percentages between 0 and 100)
            x, y, w, h = val["x"], val["y"], val["width"], val["height"]
            assert 0.0 <= x <= 100.0, f"x out of bounds: {x}"
            assert 0.0 <= y <= 100.0, f"y out of bounds: {y}"
            assert 0.0 <= w <= 100.0, f"width out of bounds: {w}"
            assert 0.0 <= h <= 100.0, f"height out of bounds: {h}"
            assert (x + w) <= 100.01, f"x + width exceeds 100%: {x + w}"
            assert (y + h) <= 100.01, f"y + height exceeds 100%: {y + h}"

            print(f"    - {label} ({r['score']:.2%}): x={x:.2f}%, y={y:.2f}%, w={w:.2f}%, h={h:.2f}%")

    # -------------------------------------------------------------
    # Test 3: FastAPI Application Endpoints (/health, /setup, /predict)
    # -------------------------------------------------------------
    print("\n" + "=" * 65)
    print("      Testing FastAPI App Endpoints (/health, /setup, /predict)      ")
    print("=" * 65)

    server.init_model()

    # 1. GET /health
    health_data = server.health()
    assert health_data.get("status") == "UP", f"Expected UP, got {health_data}"
    print(f"[PASS] GET /health returned UP: {health_data}")

    # 2. POST /setup
    setup_data = server.setup({"project": "project_2", "schema": xml_config})
    assert setup_data.get("model_version") == "yolo11n"
    print(f"[PASS] POST /setup returned 200: {setup_data}")

    # 3. POST /predict
    predict_data = server.predict({
        "tasks": [export_tasks[0]],
        "project": "project_2",
        "label_config": xml_config
    })
    assert "results" in predict_data
    assert len(predict_data["results"]) == 1
    assert "result" in predict_data["results"][0]
    detections = predict_data["results"][0]["result"]
    print(f"[PASS] POST /predict returned 200 with {len(detections)} detection(s).")
    for d in detections:
        print(f"       Found {d['value']['rectanglelabels']} at ({d['value']['x']:.1f}%, {d['value']['y']:.1f}%)")

    print("\n" + "=" * 65)
    print("      ALL FASTAPI INTEGRATION TESTS PASSED SUCCESSFULLY!      ")
    print("=" * 65)


if __name__ == "__main__":
    test_integration()
