# SAM 2 + MONAI Segmentation Project — Interview Guide

Yeh guide project ko locally run karne, uska flow samajhne, aur interview mein explain karne ke liye hai. Answers ko samajhkar apne words mein bolne ki practice karein.

---

## 1. Project ek nazar mein

Yeh ek local, prompt-guided image segmentation application hai. General images par:

- **Text prompt**, jaise `red apple` ya `fruits`, se objects dhundhe jaate hain.
- **Point prompt** se include/exclude points select kiye jaate hain.
- **Box prompt** mouse se rectangle draw karke diya jaata hai.
- Ek image ya ek folder/dataset process kiya ja sakta hai.

Medical-image mode MONAI preprocessing, NIfTI slice selection, mask export aur optional ground-truth evaluation deta hai. Medical mode mein text prompts enabled nahi hain.

## 2. Run kaise karein

Project mein SAM 2 checkpoint `checkpoints/sam2.1_hiera_tiny.pt` mein expected hai. Backend WSL2 mein, React UI Windows/PowerShell mein chalti hai. **Dono terminals khule rakhein.**

### A. Backend ki dependencies — pehli baar

PowerShell terminal:

```powershell
wsl.exe -d Ubuntu-22.04 -e bash -c "cd /mnt/c/Users/Tejal/CDAC/annotation-experiments/sam2-monai-experiment && ~/sam2_venv/bin/pip install fastapi 'uvicorn[standard]' python-multipart 'transformers>=4.46,<5' safetensors"
```

Is command ke liye pehle se banaya hua `~/sam2_venv` SAM 2 environment zaroori hai. `transformers` detector ko pehli baar load karne par Hugging Face se model weights download kiye jaate hain, isliye internet chahiye.

### B. Backend start karein

PowerShell mein:

```powershell
wsl.exe -d Ubuntu-22.04 -e bash -c "cd /mnt/c/Users/Tejal/CDAC/annotation-experiments/sam2-monai-experiment && ~/sam2_venv/bin/python3 -m uvicorn backend.app:app --host 127.0.0.1 --port 8000"
```

`127.0.0.1` backend ko sirf local machine par listen karata hai.

Backend status check karne ke liye browser mein kholein: <http://localhost:8000/api/health>. `checkpoint_found` true hona chahiye.

### C. React UI start karein — doosre terminal mein

PowerShell:

```powershell
cd C:\Users\Tejal\CDAC\annotation-experiments\sam2-monai-experiment\web
npm install
npm run dev
```

Vite ka diya hua URL browser mein kholein; aam taur par <http://localhost:5173>.

### D. UI se segmentation

**Single general image:**

1. `Single image` chunein aur image load karein.
2. Text field mein `red apple`/`fruits` likhkar **Find & segment** chunein; ya point par click karein, ya **Box** tool se drag karein.
3. Overlay check karein aur **Download mask** use karein.

**Images ka dataset/folder:**

1. `Image dataset` chunein aur PNG/JPEG/TIFF images wala folder select karein (500 images tak).
2. Images load karne ke baad text prompt dein aur **Find & segment N images** chunein.
3. Dropdown se har image aur uska status/results dekhein. Koi match na mile to image ka status `no-match` hoga.

**Medical image:**

1. `Medical image` chunein; supported 2D grayscale image ya `.nii` / `.nii.gz` volume load karein.
2. NIfTI ke liye axial slice index chunein; CT window ya MRI percentile normalization set karein.
3. Point/box prompt se segment karein. Optional ground-truth mask se Dice/IoU calculate hote hain.

## 3. Outputs kahan milte hain?

UI segmentation ke baad outputs automatically project ke `outputs/ui/` mein save karti hai:

- Single image: `outputs/ui/single/<image-id>_<image-name>/`
- Dataset: `outputs/ui/datasets/<dataset-id>_<dataset-name>/`
- Har completed image ke liye: `mask.png`, `overlay.png`, `result.json`
- Dataset ke liye: `manifest.json`, jisme image names, statuses aur output paths hote hain.

Medical CLI ke outputs `medical-2d/outputs/` mein jaate hain. UI outputs generated files hain aur git-ignored hain.

## 4. Kaun-si technology, aur kyun?

| Technology | Project mein role |
|---|---|
| React | Upload, prompt, canvas aur result dikhane wala UI |
| Vite | React development server aur production build |
| FastAPI | Local Python API, upload endpoints, validation aur segmentation routes |
| Uvicorn | FastAPI application server |
| Grounding DINO via Hugging Face Transformers | Text description se open-vocabulary object detections/boxes |
| Meta SAM 2 | Point ya box prompt ko pixel-level segmentation mask mein badalta hai |
| PyTorch | Model inference; available ho to CUDA, warna CPU |
| MONAI | Medical-slice intensity normalization aur image preparation |
| NiBabel | `.nii` / `.nii.gz` NIfTI volumes read karna |
| NumPy + Pillow | Pixel arrays, PNG masks aur overlays |

### Inference aur drawing controls: implementation detail

**Inference (Python/backend):**

- `SAM2ImagePredictor` SAM 2 checkpoint ko load karta hai. `get_predictor()` loaded predictor ko reuse karta hai; inference `torch.cuda.is_available()` ke basis par CUDA ya CPU choose karti hai.
- `torch.inference_mode()` inference-only forward pass chalata hai, isliye gradients calculate nahi hote.
- `predictor.set_image(image)` image embedding banata hai; `predictor.predict(...)` points/labels aur/or box se candidate masks aur scores return karta hai.
- Point/box flow mein multiple candidates mein se highest score wala mask liya jaata hai (`np.argmax`). Text flow mein Grounding DINO ke har detected box par SAM 2 mask banata hai, phir masks union kiye jaate hain.
- Grounding DINO ko Hugging Face Transformers ka `AutoProcessor` aur `AutoModelForZeroShotObjectDetection` load karta hai. Detection aur SAM 2 predictor shared hain, isliye FastAPI inference lock un par ek waqt mein ek request chalata hai.

**Drawing controls (React/browser):**

- Drawing ke liye alag canvas package use nahi kiya. HTML image ko React UI mein dikhaya hai; prompts ek **SVG overlay** mein render hote hain. Isse image aur boxes/points canvas ke upar saath dikhte hain.
- Native Pointer Events (`onPointerDown`, `onPointerMove`, `onPointerUp`) point clicks aur box drag detect karte hain. Box drag ke waqt `setPointerCapture()` pointer ko same image stage ke saath rakhta hai, chahe mouse stage ke bahar nikal jaaye.
- `getBoundingClientRect()` browser mein displayed image ka size deta hai. Pointer location ko original image dimensions (`image.width`, `image.height`) mein scale karke SAM 2 ko sahi pixel coordinates bheje jaate hain.
- Points, include/exclude labels aur box React state mein hote hain. Ye JSON ke roop mein FastAPI endpoint ko bheje jaate hain; backend request validate karke model inference chalata hai.

### Grounding DINO: kya hai aur is project mein kyun?

Grounding DINO ek **open-set / open-vocabulary object-detection model** hai. Isko image aur natural-language text query dene par yeh matching objects ke bounding boxes aur confidence scores predict karta hai; kisi fixed class list mein pehle se object add karna zaroori nahi hota.

Is project mein ise isliye use kiya kyunki SAM 2 ke hamare prompt workflow ko point/box chahiye, text description nahi. User `red apple` likhta hai → Grounding DINO likely apple ka box dhoondhta hai → SAM 2 us box ke andar pixel-level mask banata hai. Isse natural-language based “find & segment” workflow milta hai. Detection perfect nahi; har output review karna chahiye.

### License aur companies mein use

- Official [Grounding DINO GitHub repository](https://github.com/IDEA-Research/GroundingDINO) ka code **Apache License 2.0** hai.
- Hamare configured [Grounding DINO Tiny Hugging Face model card](https://huggingface.co/IDEA-Research/grounding-dino-tiny) par bhi **Apache-2.0** diya hai.
- Apache-2.0 ek permissive license hai. Aam taur par companies is licensed code/model ko commercial products/services mein use, modify aur distribute kar sakti hain. License text/attribution notices preserve karna aur modifications par notice dena hota hai; poora license review karein.
- **Important:** license har cheez par automatically apply nahi hota. Exact checkpoint/model card, dependency licenses, datasets, trademarks, patents, privacy aur target country ke applicable rules alag se check karein. Business/legal launch se pehle apni company ke legal/licensing review ko follow karein. Yeh legal advice nahi hai.

Yeh answer SAM 2 aur is project ke baaki dependencies ki licensing ka substitute nahi hai—har component ka exact license separately verify karna chahiye.

### Text-to-mask flow

```text
Text: "red apple"
  → Grounding DINO: apple ke boxes + detection scores
  → SAM 2: har box ka pixel mask
  → Combined mask + overlay + result.json
```

Grounding DINO uploaded image par local backend mein chalta hai. Model weights pehli baar Hugging Face se download hote hain; uploaded image Hugging Face ko nahi bheji jaati.

### Point/box flow

```text
Image + user points/box
  → SAM 2 image predictor
  → Mask PNG + overlay PNG + result.json
```

### Medical-image flow

```text
2D scan / NIfTI volume
  → MONAI intensity scaling / slice preparation
  → grayscale slice ko RGB mein badalna
  → SAM 2 + point/box prompt
  → mask; reference mask ho to Dice/IoU
```

## 5. Interview ke liye short project introduction

> “Maine SAM 2 aur MONAI ke around ek local image-segmentation application banayi. General images mein user text prompt, point, ya bounding box se target select kar sakta hai. Text prompt ke liye Grounding DINO object ke boxes locate karta hai, phir SAM 2 har box ka segmentation mask banata hai. React frontend FastAPI backend se baat karta hai. Single images ke saath folder-based batch processing bhi hai; har output aur dataset manifest automatically save hota hai. Medical mode mein MONAI aur NiBabel use karke 2D ya NIfTI slice normalize karke segment karte hain aur optional ground truth ke against Dice/IoU calculate karte hain. Yeh research/demo tool hai, clinical diagnosis tool nahi.”

Apne actual contribution aur apne machine par tested features hi interview mein claim karein.

## 6. Interview questions aur practice answers

### Q1. Project ka main objective kya hai?

**Sample answer:** Image mein user ke bataye hue target ka segmentation mask banana, manual pixel-by-pixel drawing kam karna, aur result ko review/export karna. Tool promptable hai—user text, points, ya box deta hai.

### Q2. Object detection aur image segmentation mein kya difference hai?

**Sample answer:** Detection object ko class, score aur rectangular bounding box se identify karta hai. Segmentation us object ke exact pixels ki mask boundary deta hai. Is project mein Grounding DINO detection karta hai aur SAM 2 mask banata hai.

### Q3. Text ko seedha SAM 2 ko kyun nahi dete?

**Sample answer:** Is implementation mein SAM 2 ko visual prompts—points ya boxes—diye jaate hain. Grounding DINO text description ko object boxes mein badalta hai; un boxes ko SAM 2 input bana kar masks milte hain.

### Q3a. Grounding DINO kya hai, kyun use kiya, aur company ise use kar sakti hai?

**Sample answer:** Grounding DINO ek open-vocabulary text-guided object detector hai. Is project mein yeh natural-language prompt ko object boxes mein convert karta hai, kyunki SAM 2 ko hamare workflow mein point/box prompt chahiye; SAM 2 phir exact mask banata hai. Official Grounding DINO repo aur hamare Tiny checkpoint ke listed licenses Apache-2.0 hain, jo companies ko aam taur par commercial use ki permission dete hain—license conditions follow karke. Production decision se pehle exact code/checkpoint, dependencies aur business use ka legal review karna chahiye.

### Q4. `red apple` prompt par kya hota hai?

**Sample answer:** Grounding DINO image mein prompt se milte objects aur unke boxes/scores predict karta hai. SAM 2 har box ka mask banata hai. UI matches aur combined mask dikhati hai. Result proposal hai—missed ya incorrect detections ko check karna padta hai.

### Q5. Agar detector ko koi object na mile to?

**Sample answer:** API `no-match` response/status deti hai; dataset manifest mein bhi image ka status save hota hai. User shorter/general prompt try kar sakta hai, ya manual point/box prompting use kar sakta hai.

### Q6. Foreground aur exclude points kaise kaam karte hain?

**Sample answer:** Foreground point batata hai ki kaunsa region include karna hai; exclude/background point doosre region ko mask se bahar rakhne mein madad karta hai. SAM 2 in prompts se mask refine karta hai.

### Q7. Dataset mode kya karta hai?

**Sample answer:** UI folder se supported images load karti hai aur ek text prompt har image par run karti hai. User dropdown se per-image result dekh sakta hai; image fail ho ya match na mile to status alag record hota hai.

### Q8. Results ko images se kaise link karte hain?

**Sample answer:** Single image ko unique output folder milta hai. Dataset mein per-image index/name ke saath outputs hote hain, aur manifest original relative filename, status aur output paths store karta hai. Isse same filenames wali images bhi alag rehti hain.

### Q9. FastAPI aur React ka interaction kaise hota hai?

**Sample answer:** React image aur prompt backend ke REST endpoint ko bhejta hai. FastAPI input validate karta hai, model inference chalata hai aur JSON metadata/URLs return karta hai. Mask/overlay alag image endpoints se read kiye jaate hain.

### Q10. Model ko har request par reload karte hain?

**Sample answer:** Nahi. SAM 2 predictor aur text detector ko process memory mein lazily load karke reuse kiya jaata hai. Text detector ke weights first use par download hote hain aur Hugging Face cache mein rehte hain.

### Q11. MONAI aur NiBabel ki kya zaroorat hai?

**Sample answer:** NiBabel NIfTI volume files ko read karta hai. MONAI medical image ki intensity range normalize karta hai—jaise CT window ya MRI percentile scaling. Selected 2D slice ko SAM 2 ke RGB input format mein convert kiya jaata hai.

### Q12. Dice aur IoU kya measure karte hain?

**Sample answer:** Dono predicted mask aur ground-truth mask ka overlap measure karte hain. Dice = `2 × intersection / (predicted pixels + ground-truth pixels)`; IoU = `intersection / union`. Accurate evaluation ke liye reference mask same slice aur spatial alignment mein hona chahiye.

### Q13. Model score aur Dice score mein kya farq hai?

**Sample answer:** Model score model ka apna confidence/quality estimate hai; ground truth se accuracy ka direct proof nahi. Dice/IoU prediction aur aligned labelled mask compare karke nikalte hain.

### Q14. CPU par performance kaise handle hoti hai?

**Sample answer:** App CUDA available ho to GPU, nahi to CPU use karti hai. CPU par inference slow ho sakta hai, khaaskar pehli baar model load/download karte waqt. Image size, model-load time aur inference time measure karke chhota checkpoint/GPU evaluate kiya ja sakta hai.

### Q15. Is project ki limitations kya hain?

**Sample answer:** Open-vocabulary detector objects miss kar sakta hai ya galat match kar sakta hai; SAM 2 mask ko verify/refine karna zaroori hai. Medical SAM 2 pipeline anatomy-specific trained clinical model nahi hai. DICOM series support nahi hai. Dataset batch filhaal general PNG/JPEG/TIFF images ke liye hai.

### Q16. Medical tool ko diagnosis ke liye use kar sakte hain?

**Sample answer:** Nahi. Yeh research/demo workflow hai. Medical masks ko qualified professional ke through verify karna chahiye; yeh diagnosis ya treatment decisions ke liye nahi hai.

### Q17. Inference ke waqt error aaye to aap kaise debug karenge?

**Sample answer:** Pehle `/api/health` check karunga—backend chal raha hai aur SAM 2 checkpoint mila ya nahi. Phir input format/size, terminal logs, Python dependencies, first-time model download/internet aur CPU/GPU availability check karke upload, detection aur mask endpoints ko alag validate karunga.

### Q18. Drawing UI mein canvas ya drawing library use ki?

**Sample answer:** Konva jaisi external drawing library nahi. React state aur browser ke native Pointer Events se click/drag handle kiya aur SVG overlay se point/rectangle draw kiye. Screen coordinates ko displayed image ke bounds se original image-pixel coordinates mein scale karke backend ko bheja.

### Q19. Inference controls mein kya use kiya?

**Sample answer:** PyTorch `torch.inference_mode()` ke andar cached `SAM2ImagePredictor` use kiya. Image ko `set_image()` se set karke point/label ya box `predict()` ko diya; multimask candidates mein top score wala mask select hota hai. Text mode mein Transformers ke Grounding DINO processor/model pehle boxes deta hai, jin par SAM 2 segmentation karta hai. System CUDA available ho to GPU, warna CPU use karta hai.

### Q20. Aage is project ko kaise improve karenge?

**Sample answer:** Dataset jobs ke liye resumable background queue/progress, output download as ZIP, model/threshold controls, prompt editing, manual mask correction, aur medical formats/affine-aware ground-truth alignment add karunga. Clinical use ke liye validated modality-specific models aur formal evaluation zaroori hogi.

### Q21. YOLO bhi segmentation support karta hai (YOLO11-seg), toh YOLO ki jagah SAM 2 kyun use kiya?

**Sample answer:**
1. **Closed-set vs Zero-shot:** Pre-trained YOLO sirf fixed 80 classes (COCO) ko segment kar sakta hai. Agar koi unseen object, industrial defect ya medical scan aaye, toh YOLO bina nayi training/fine-tuning ke fail ho jata hai. Jabki SAM 2 ek **Foundation Model** hai jo 1 Billion+ masks par trained hai aur zero-shot tareeqe se duniya ke kisi bhi object ya anatomical structure ko bina kisi training ke segment kar deta hai.
2. **Interactive Promptability:** YOLO autonomous detection karta hai, usme human prompt (point click ya custom box) guidance nahi hoti. SAM 2 **prompt-driven** hai — user positive click se area add aur negative click se unwanted area instantly cut kar sakta hai.
3. **Use-case difference:** YOLO fast video stream processing ke liye best hai; SAM 2 high-precision data annotation aur dataset creation ke liye industry standard hai.

### Q22. MedSAM model kyun use nahi kiya? MedSAM vs Meta SAM 2 + MONAI mein kya farq hai?

**Sample answer:**
1. **Architecture & Foundation:** MedSAM purane SAM 1 (2023) ko medical datasets par fine-tune karke banaya gaya ek domain-specific model hai. Hum **Meta ka latest SAM 2.1 (2024 Hiera architecture)** use kar rahe hain, jo memory-efficient hai aur CPU par bhi ~100 ms me inference deta hai.
2. **Framework Alignment:** Hamare experiment ka core objective pre-trained foundation model ke sath **MONAI** (Medical Open Network for AI) framework ki integration demonstrate karna tha. MONAI specialized medical radiometry transforms (CT Hounsfield windowing, MRI percentile normalization) handle karta hai, aur SAM 2 zero-shot segmentation karta hai. Isse bina kisi model fine-tuning ya retraining ke zero-shot medical segmentation achieve hoti hai.

### Q23. Medical 2D mein natural photo (jaise dog ya car) kyun use nahi kar sakte?

**Sample answer:**
1. **Radiometry & Dynamic Range:** Natural images (jaise dog, car) standard 8-bit RGB (0–255 pixel values) hoti hain. In contrast, medical modalities (CT, MRI) 12-bit ya 16-bit wide dynamic ranges me hoti hain (jaise CT scan ke Hounsfield Units -1000 se +1000 tak hote hain).
2. **MONAI Preprocessing Relevance:** MONAI ka main purpose medical contrast windows (jaise Soft Tissue Window [-160, 240 HU] ya Lung Window [-1000, -400 HU]) apply karke organs ko visible banana hai. Natural photos par MONAI windowing ka koi mathematical matlab nahi hota.
3. **Clinical Evaluation:** Medical mode ka objective **Dice Similarity Coefficient (DSC)** aur **IoU** calculate karna hai against a Ground-Truth organ/lesion mask, jo sirf authentic medical scans par hi valid hota hai.

### Q24. Segmentation run hone ke baad kaunse 4 tarike ke outputs generate hote hain aur kyun?

**Sample answer:**
Har run par outputs/ directory mein 4 specific files save hoti hain:
1. **[name]_[prompt]_mask.png (Binary PNG Mask):** 8-bit black & white image (0=background, 255=foreground) jo Label Studio, CVAT ya kisi bhi standard annotation tool me directly import ho sakti hai.
2. **[name]_[prompt]_mask.npy (Raw NumPy Array):** 2D binary matrix (values 0 and 1) jo downstream deep learning training, 3D volume reconstruction ya automated metrics calculation ke liye programmatic format hai.
3. **[name]_[prompt]_overlay.png (Visual Superimposed Image):** Original image ke upar 50% opacity wala colored mask aur prompt markers (green star for point prompt, yellow dashed rectangle for box prompt). Yeh human review aur presentation ke liye hota hai.
4. **results.csv (Audit & Latency Log):** Model checkpoint, image dimensions, prompt type, model loading latency, inference latency (~0.11 s on CPU), confidence scores aur (medical mode mein) Dice/IoU scores ka complete audit trail.

### Q25. Agar human annotator ko mask modify/edit karna ho, toh workflow kya hoga?

**Sample answer:**
Human correction do levels par hoti hai:
1. **Algorithmically (Interactive Prompting in SAM 2):**
   * Agar koi part chhut gaya (under-segmentation): User missed part par **Positive Point (label=1)** click karega -> mask expand ho jayega.
   * Agar koi unwanted part ya shadow aa gaya (over-segmentation): User extra part par **Negative Point (label=0)** click karega -> mask subtract ho jayega.
   * SAM 2 image embeddings ko RAM me cache karke rakhta hai, isliye har correction click sirf **~50 ms** me execute hoti hai.
2. **UI Tooling Level (Label Studio Integration):**
   * Generated mask Label Studio UI me editable brush/polygon ban kar load hota hai. Annotator **Brush Tool** se fill kar sakta hai aur **Eraser Tool** se excess boundary hata kar 100% accurate ground-truth bana kar save karta hai.

### Q26. WSL2 mein virtual environment ko /mnt/c/ ke bajaye native ~/sam2_venv par kyun banaya?

**Sample answer:**
WSL2 ke andar cross-filesystem I/O (Linux kernel accessing Windows NTFS drive via 9P protocol /mnt/c/) metadata-heavy operations par **10 se 30 guna slow** hota hai. Jab pip hazaaron chhote Python package files install karta hai, toh /mnt/c/ par install 30+ minutes tak stall/freeze ho jata hai. Isliye virtual environment ko native Linux ext4 filesystem (/home/tejal/sam2_venv) par banaya jahan installation 1–2 minute me complete ho gayi, jabki experiment code aur datasets Windows shared drive (/mnt/c/...) par easily accessible rahe.

## 7. Medical CLI example

WSL2 shell mein project directory se:

```bash
~/sam2_venv/bin/python3 medical-2d/run_medical_sam2.py \
  --image medical-2d/data/scan.nii.gz \
  --slice-index 40 \
  --window ct-soft-tissue \
  --points '250,200;100,50' \
  --point-labels '1,0' \
  --ground-truth medical-2d/data/mask.nii.gz
```

Box prompt ke liye `--box 'x_min,y_min,x_max,y_max'` use karein; kam-se-kam ek point ya box dena zaroori hai.

## 8. Common issues

| Issue | Kya check karein |
|---|---|
| UI mein `Backend offline` | Backend terminal chal raha hai? `/api/health` khulta hai? |
| `Checkpoint not found` | `checkpoints/sam2.1_hiera_tiny.pt` file available hai? |
| Text prompt pe pehli baar slow/fail | Internet connection, Transformers install, aur Hugging Face model download/cache check karein. |
| Dataset image fail | PNG/JPG/JPEG/TIF/TIFF format, image file validity aur 256 MB upload limit check karein. |
| NIfTI error | `.nii`/`.nii.gz` file, axial slice range aur selected CT/MRI intensity window verify karein. |
| Mask kharab lagti hai | Doosra/general prompt, extra include/exclude point, ya manual box try karke result visually inspect karein. |

## 9. Final interview reminder

- **Prompt** batata hai *kya* segment karna hai; **model** mask *kaise* propose karta hai.
- **Grounding DINO = text-guided object localization. SAM 2 = prompt-guided segmentation.**
- **MONAI/NiBabel = medical image/slice preparation.**
- Demo mein result ke saath inference time, score, output files aur limitations bhi batayein.
- Apne actual contribution, tested hardware aur verified results ke baare mein hi sach boliye.


---

## 10. Medical UI Step-by-Step Walkthrough (Khud UI Par Test Karne Ka Tarika)

Agar aapko Web UI par khud Brain MRI ya Chest CT scan load karke prompt-based segmentation aur ground-truth evaluation test karna hai, toh yeh simple steps follow karein:

### Step 1: Backend aur Frontend Start Karein
**Terminal 1 (Backend - WSL2):**
```powershell
wsl.exe -d Ubuntu-22.04 -e bash -c "cd /mnt/c/Users/Tejal/CDAC/annotation-experiments/sam2-monai-experiment && ~/sam2_venv/bin/python3 -m uvicorn backend.app:app --host 127.0.0.1 --port 8000"
```

**Terminal 2 (Frontend - Windows):**
```powershell
cd C:\Users\Tejal\CDAC\annotation-experiments\sam2-monai-experiment\web
npm run dev
```
Browser mein open karein: **`http://localhost:5173`** (ya 5174 agar 5173 busy ho).

---

### Step 2: Medical Mode Select Karein
1. Top tab bar par **"Medical image [MONAI]"** par click karein.
2. Ab aapke samne Medical-specific controls aa jayenge.

---

### Step 3: Medical Scan Upload Karein
1. **"Choose an image"** upload zone par click karein.
2. File chunein:
   * **Brain MRI:** `sam2-monai-experiment/medical-2d/data/brain_mri_slice.png`
   * **Chest CT:** `sam2-monai-experiment/medical-2d/data/chest_ct_slice.png`
   * **3D NIfTI Volume:** `sam2-monai-experiment/medical-2d/data/brain_mri_volume.nii.gz` (is case mein axial slice number jaise `8` enter karein).
3. **Intensity Normalization dropdown:**
   * Brain MRI ke liye: `MRI / auto percentile`
   * Chest CT ke liye: `CT · lung` (agar nodule dekhna hai) ya `CT · soft tissue`
4. **"Load selected image"** button dabayein. Image canvas par visible ho jayegi!

---

### Step 4: Prompt Add Karein (Point ya Box)
* **Box Tool (Recommended for High Accuracy):**
  1. Tool switch mein **"□ Box"** chunein.
  2. Mouse se lesion/tumor ke charon taraf ek rectangle drag karke draw karein.
* **Point Tool:**
  1. Tool switch mein **"＋ Point"** chunein.
  2. Tumor ke upar click karein (Green positive dot `Include` add hoga).
* **"Generate mask"** button dabayein.
  * Model 2-3 seconds mein Dodger-Blue transparent mask overlay render kar dega!

---

### Step 5: Ground-Truth Mask Load Karke Dice & IoU Dekhein (Live Verification)
1. Canvas ke left side me **"03 Evaluate (optional)"** section par jayein.
2. **"Ground-truth mask"** par file select karein:
   * Agar Brain MRI load kiya hai: `sam2-monai-experiment/medical-2d/data/brain_mri_tumor_gt.png`
   * Agar Chest CT load kiya hai: `sam2-monai-experiment/medical-2d/data/chest_ct_nodule_gt.png`
3. **"Load ground truth"** button dabayein.
4. Screen par turant **Dice Score** (e.g. `98.8%`) aur **IoU Score** (e.g. `97.6%`) display ho jayega!
5. Result automatically aapke [`medical-2d/outputs/single/`](../medical-2d/outputs/single/) folder me save ho jayega.

---

## 11. Benchmark Results Ke Terms (Aasan Bhasha Mein Samjhein)

Interview ya presentation me in 7 terms ko simple bhasha me aise explain karein:

### 1. Modality & Scan (मशीन का प्रकार / इमेजिंग का तरीका)
* **Matlab:** Medical scan kis machine/physics se liya gaya hai.
* **Examples:**
  * **MRI (Magnetic Resonance Imaging):** Magnetic fields aur radio waves se soft tissues (jaise brain, muscles, tumors) ka high-contrast detail deta hai.
  * **CT (Computed Tomography):** Multiple X-ray angles se body ke cross-sectional slices banata hai (jaise lungs, bones, chest).
  * **X-Ray:** 2D shadowgram (bones aur chest infections ke liye).

### 2. Slice (3D शरीर की 2D कटिंग / परत)
* **Matlab:** CT ya MRI machine body ka 3D volume scan karti hai (jaise bread ki poori loaf). Ek **Slice** us bread ka ek single 2D slice/tukda hota hai (jaise axial cross-section slice index 8). Hamara model 2D slice-by-slice segment karta hai.

### 3. MONAI Window (चश्मे का लेंस / कंट्रास्ट फ़ोकस)
* **Matlab:** CT scan me pixel values Hounsfield Units (-1000 se +1000) me hoti hain jise human eye ek sath nahi dekh sakti.
* **Windowing:** Yeh ek specific numerical range ko filter karke target tissue ko visible banata hai:
  * `ct-lung` (`-1000 to +400 HU`): Lungs ki hawa aur nodules saaf dikhte hain.
  * `ct-soft-tissue` (`-160 to +240 HU`): Liver, kidney, muscles saaf dikhte hain.
  * `percentile` (`1% to 99%`): Brain MRI ke dynamic range ko auto-normalize karta hai.

### 4. Prompt Type (यूज़र का इशारा)
* **Matlab:** Model ko hum kya guidance de rahe hain:
  * **Point Prompt:** Screen par ek click (jaise tumor ke center par green dot).
  * **Box Prompt:** Object ke aas-paas mouse se banaya gaya rough rectangle `[x_min, y_min, x_max, y_max]`. Box prompt model ko exact location aur size ki boundary de deta hai, isliye iska accuracy result point se kafi zyada hota hai.

### 5. DSC — Dice Similarity Coefficient (ओवरलैप स्कोर / मैचिंग प्रतिशत)
* **Matlab:** Model ka banaya hua mask asli doctor ke ground-truth mask se kitne percent match kar raha hai.
* **Formula:** $Dice = (2 * Intersection) / (|A| + |B|)$
* **Simple Example:** Agar Dice Score **0.98 (98%)** hai, iska matlab predicted mask aur asli mask 98% ek-doosre ke upar perfectly match kar rahe hain. 0.85+ medical segmentation me bohot accha maana jata hai.

### 6. IoU Score — Intersection over Union / Jaccard Index (शुद्ध ओवरलैप अनुपात)
* **Matlab:** Dono masks ke common hisse (Intersection) ko dono ke total combined hisse (Union) se divide karte hain.
* **Formula:** $	ext{IoU} = rac{	ext{Common Pixels}}{	ext{Total Combined Pixels}}$
* **Difference from Dice:** IoU Dice ke mukable thoda zyada strict hota hai (e.g. agar Dice 98% hai, toh IoU ~96-97% hota hai).

### 7. CPU Latency (समय / स्पीड)
* **Matlab:** Bina kisi mehenge GPU ke, normal Intel/AMD computer processor par model ko image process karke mask draw karne me kitna waqt laga. Hamare system me yeh sirf **2.7 se 3.3 seconds** lag raha hai, jo interactive labeling ke liye kafi practical hai.

---

## 12. Naye Important Interview Questions (Q27 — Q31)

### Q27. Medical mode mein Text Prompt (jaise 'tumor' ya 'lung') kyun nahi use kiya?

**Sample answer:**
Text-to-box detectors (jaise Grounding DINO) web aur natural images par train hote hain (jisme dogs, cars, food, objects hote hain). Medical scans me 'lung nodule' ya 'glioblastoma' text queries natural vision models ke liye out-of-distribution aur un-reliable hoti hain. Galat medical box predict hone par clinical risk hota hai. Isliye medical mode mein **Doctor/Radiologist ka direct Visual Guidance (Point ya Bounding Box click)** use kiya jata hai taaki accurate human-guided segmentation ho.

### Q28. Dice Score aur IoU Score mein kya difference hai?

**Sample answer:**
Dono segmentation overlap measure karte hain, lekin mathematical penalty alag hoti hai:
* **Dice:** True Positives ko 2x weight deta hai ($rac{2 	imes 	ext{TP}}{2	ext{TP} + 	ext{FP} + 	ext{FN}}$). Yeh medical literature (MICCAI, RSNA) ka standard metric hai kyunki yeh small lesions/tumors ke size imbalance ko balance karta hai.
* **IoU (Jaccard):** Union se divide karta hai ($rac{	ext{TP}}{	ext{TP} + 	ext{FP} + 	ext{FN}}$). IoU Dice se mathematically stricter hota hai ($IoU = rac{Dice}{2 - Dice}$).

### Q29. Normal 0-to-1 normalization ke bajaye MONAI Hounsfield Windowing kyun zaroori hai?

**Sample answer:**
CT scans me pixel values physical radiodensity units (Hounsfield Units - HU) me calibrated hoti hain. Air = -1000 HU, Water = 0 HU, Bone = +1000 HU. Agar hum poore volume ko bina windowing ke simple min-max [0, 1] me scale karein, toh bone (+1000) aur air (-1000) ke beech ke extreme gap ki wajah se soft tissues (jo sirf 20 se 60 HU ke beech hote hain) pure flat aur invisible ho jayenge. **MONAI ScaleIntensityRange** specific diagnostic window (jaise soft-tissue [-160, +240]) ko 0-255 range me map karta hai, jisse soft-tissue contrast 100% visible ho jata hai.

### Q30. 3D NIfTI volume mein se 2D slice kaise extract hoti hai aur SAM 2 ko kaise di jaati hai?

**Sample answer:**
NiBabel library 3D volume ko canonical orientation `(x, y, z)` mein load karti hai. User-selected slice index (jaise `z = 8`) par 2D array extract kiya jata hai. Phir MONAI transform us 2D single-channel float array par intensity windowing apply karta hai aur 8-bit [0, 255] grayscale banata hai. Kyunki SAM 2 image encoder 3 RGB channels expect karta hai, hum `np.repeat(slice[:, :, None], 3, axis=2)` use karke single grayscale channel ko 3 identical RGB channels me convert karte hain bina spatial resolution change kiye.

### Q31. Ground-Truth mask ke sath automatic alignment kaise verify hoti hai?

**Sample answer:**
Jab user ground-truth mask upload karta hai, backend verify karta hai ki mask ke dimensions `(height, width)` displayed medical image ke exact equal hon. Agar 3D NIfTI mask hai, toh same slice index `z` extract kiya jata hai. Phir boolean arrays (`prediction == True` vs `ground_truth == True`) generate karke pixel-by-pixel intersection, union, aur Dice similarity coefficient live calculate kiya jata hai.
