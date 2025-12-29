# 📈 Stock Name Recognition & Correction System
**Advanced Image-based KOSPI/KOSDAQ Stock Name Extraction & Visual Shape Correction Engine**

This project provides a robust solution for extracting stock names from financial screenshots (MTS/HTS). It features a unique **Microscopic Correction Engine** that bridges the gap between raw OCR output and actual market data by analyzing visual stroke similarities.

---

## 🚀 Key Features

* **Adaptive Image Pre-processing**: Utilizes `OpenCV` with `INTER_LANCZOS4` interpolation and adaptive thresholding to enhance low-quality mobile screenshots.
* **Visual Shape Normalization**: A custom-built mapping logic that treats English alphabets and Hangul strokes as unified geometric shapes to fix common OCR hallucinations.
* **Grapheme-level Levenshtein Analysis**: Decomposes Hangul into Jamo (phonemes) to calculate structural similarity, ensuring high correction accuracy even with 1-2 missing strokes.
* **Automated Grid Detection**: Intelligently segments multi-column layouts (4-column support) and isolates the stock name area for targeted recognition.
* **Real-time Market Data Sync**: Dynamic verification against the latest KRX/KOSPI/KOSDAQ listings via `FinanceDataReader`.

---

## 🧠 Core Logic: Visual Shape Mapping & Correction
The engine handles complex OCR errors by mapping visually similar geometric patterns across different character sets.

### 1. Geometric Stroke Mapping
| OCR Error (Input) | Correct Logic (Target) | Visual Justification |
| :--- | :--- | :--- |
| `D`, `L`, `17`, `U` | `ㄴ` | Similarity in vertical/horizontal right-angle strokes |
| `0`, `O`, `@` | `ㅇ` | Circular symmetry confusion in low-resolution scans |
| `W`, `VV`, `XV` | `W`, `M` | Handling character splitting due to wide stroke width |

### 2. Complex Structural Reconstruction
| OCR Error (Input) | Correct Logic (Target) | Pattern Recognition |
| :--- | :--- | :--- |
| `DL` | `노타`, `마` | Recovery of cluttered strokes in dense Korean characters |
| `I` , `l` | `ㅣ` | Vertical line ambiguity correction |
| `7-` | `구` | Number-to-Hangul shape recovery |

### 3. Jamo-Level Fuzzy Matching
The engine performs a 3-step validation:
1.  **Normalization**: `Input Text` → `Visual Shape Mapping`
2.  **Decomposition**: `삼성` → `ㅅ, ㅏ, ㅁ, ㅅ, ㅓ, ㅇ`
3.  **Scoring**: Calculates Levenshtein distance at the phoneme level with extra weight on the **initial consonant (Chosung)**.

---

## 🛠 Tech Stack
* **Core**: Python 3.x
* **Computer Vision**: `OpenCV` (High-res Resizing, Gaussian Blur, Adaptive Threshold)
* **OCR Engine**: `EasyOCR` (Multi-language Support: Ko, En)
* **Data Science**: `Pandas`, `NumPy`
* **String Metrics**: `Levenshtein`
* **Financial Data**: `FinanceDataReader` (KRX Stock Listing)

---

## 📋 Installation & Usage
1.  **Clone the repository**:
    ```bash
    git clone [https://github.com/muhrang/OCR.git](https://github.com/muhrang/OCR.git)
    ```
2.  **Install Dependencies**:
    ```bash
    pip install opencv-python easyocr pandas numpy FinanceDataReader python-Levenshtein
    ```
3.  **Run on Google Colab**:
    * Enable **GPU Acceleration** (T4) for 5x faster processing.
    * Execute `main.py` and upload your screenshot when prompted.
