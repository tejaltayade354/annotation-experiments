"""
Direct prediction pusher - bypasses Label Studio UI.
Calls YOLO server -> gets predictions -> pushes them directly to Label Studio via API.
"""
import sys
import requests
import json

# ============================================================
# CHANGE THIS TO YOUR LABEL STUDIO API TOKEN
# (http://localhost:8081 -> Profile -> Account & Settings -> Access Token)
# ============================================================
API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJ0b2tlbl90eXBlIjoicmVmcmVzaCIsImV4cCI6ODEwMDkwMTQ5OCwiaWF0IjoxNzkzNzAxNDk4LCJqdGkiOiJjYWE5ODk5MWRmYmM0MWVjOWI5ZGY5OTdlOWI4NWI1YiIsInVzZXJfaWQiOiIxIn0.7axUzOoraqMWjFAF4kE-ICR23w1CvnrWj26rFB5k3bo"  # <-- PASTE YOUR TOKEN HERE
# ============================================================

LS_URL = "http://localhost:8081"
YOLO_URL = "http://localhost:9090"
PROJECT_ID = 2  # Your Label Studio project ID

headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}

xml = """<View>
  <Image name="image" value="$image"/>
  <RectangleLabels name="label" toName="image">
    <Label value="Airplane"/><Label value="Car"/><Label value="Dog"/>
    <Label value="Female"/><Label value="Male"/><Label value="Mushroom"/>
    <Label value="apple"/><Label value="tomato"/><Label value="Cabbage"/>
    <Label value="Carrot"/><Label value="Corn"/><Label value="Broccoli"/>
    <Label value="Onion"/><Label value="Paprica Yellow Pepper"/>
    <Label value="Coriander"/><Label value="Green Bean"/>
  </RectangleLabels>
</View>"""

print("=== Fetching tasks from Label Studio ===")
r = requests.get(f"{LS_URL}/api/tasks?project={PROJECT_ID}", headers=headers, timeout=10)
if r.status_code != 200:
    print(f"ERROR fetching tasks: {r.status_code} {r.text}")
    sys.exit(1)

tasks = r.json().get("tasks", r.json() if isinstance(r.json(), list) else [])
print(f"Found {len(tasks)} tasks")

print("\n=== Getting YOLO predictions ===")
pred_response = requests.post(
    f"{YOLO_URL}/predict",
    json={"tasks": tasks, "label_config": xml},
    timeout=60
)
predictions = pred_response.json().get("results", [])
print(f"Got predictions for {len(predictions)} tasks")

print("\n=== Pushing predictions to Label Studio ===")
pushed = 0
for task, pred in zip(tasks, predictions):
    task_id = task["id"]
    result = pred.get("result", [])
    score = pred.get("score", 0.0)

    if not result:
        print(f"  Task {task_id}: No detections, skipping")
        continue

    det_labels = [r["value"]["rectanglelabels"][0] for r in result]
    print(f"  Task {task_id}: {len(result)} detections -> {det_labels}")

    # Delete old YOLO predictions for this task first
    old_preds = requests.get(f"{LS_URL}/api/predictions?task={task_id}", headers=headers, timeout=5)
    if old_preds.status_code == 200:
        for old in old_preds.json():
            if old.get("model_version") == "yolo11n":
                requests.delete(f"{LS_URL}/api/predictions/{old['id']}", headers=headers, timeout=5)

    # Push new prediction
    payload = {
        "task": task_id,
        "result": result,
        "score": score,
        "model_version": "yolo11n"
    }
    resp = requests.post(f"{LS_URL}/api/predictions/", headers=headers, json=payload, timeout=10)
    if resp.status_code in (200, 201):
        print(f"    -> Pushed to Label Studio ✅")
        pushed += 1
    else:
        print(f"    -> ERROR: {resp.status_code} {resp.text}")

print(f"\n=== Done! Pushed predictions for {pushed} tasks ===")
print(f"Open http://localhost:8081/projects/{PROJECT_ID}/data to see predictions!")

