# AI-Powered E-Mandi (AgriGrade AI)
## Comprehensive Technical Project Report & Academic Documentation
**Empowering Indian Agriculture through Computer Vision, Objective Quality Certification, and Disintermediated Digital Commerce**

---

## Executive Summary & Abstract

Traditional agricultural commerce across India's Agricultural Produce Market Committee (APMC) mandis has long been plagued by subjective visual inspection, asymmetric information, monopolistic commission agents (arhatiyas), and high post-harvest value destruction. Smallholder farmers often absorb heavy price deductions (up to 30–40%) because quality assessment is entirely qualitative, discretionary, and unverified.

**AI-Powered E-Mandi (AgriGrade AI)** is an end-to-end, full-stack, multilingual agricultural trade platform that automates produce grading using deep learning computer vision and issues cryptographically verifiable digital certificates. Powered by a fine-tuned **Ultralytics YOLO11n** object detection neural network trained on thousands of tomato instances, the system identifies fresh and defective produce, quantifies defect percentages, calculates caliber/pixel area metrics, and maps harvest lots to AGMARK-aligned quality tiers (Grade A, Grade B, Grade C). 

The platform couples this AI grading pipeline with a high-integrity direct-trade marketplace. By leveraging tamper-resistant QR-linked digital quality certificates, atomic inventory reservation locks, multilingual localization (English, Hindi, and Marathi), and a mobile-first responsive interface (tested down to 360px viewports), AgriGrade AI bridges the gap between rural farmers and institutional/wholesale buyers, eliminating predatory middlemen and delivering true price discovery to Indian agriculture.

---

## 1. Problem Statement & Motivation

### 1.1 The Classical Mandi Dilemma
1. **Subjective Quality Assessment:** In physical mandis, produce quality is determined visually in seconds by middlemen without standardized measurements. Farmers have no scientific recourse when their harvest is downgraded.
2. **Asymmetric Pricing & Heavy Intermediation:** Multiple layers of intermediaries take between 15% to 25% of the total transaction value while providing minimal value addition, depressing farm-gate prices.
3. **High Post-Harvest Spoilage:** Delayed physical inspections and multiple physical hand-offs lead to 15-20% spoilage in perishables like tomatoes before reaching consumption centers.
4. **Lack of Verifiable Provenance:** Wholesalers and bulk institutional buyers (e.g., modern retail, food processors) struggle to purchase directly from farm gates due to the absence of reliable, remote quality certification.
5. **Linguistic and Digital Divide:** Most existing agricultural portals operate primarily in English or non-localized Hindi, alienating smallholder rural farmers.

---

## 2. System Architecture & Tech Stack

The platform is designed as a modular, decoupled microservices architecture comprising three core operational tiers:

```mermaid
flowchart TD
    subgraph ClientLayer ["Client Layer (Farmer / Buyer / Verifier)"]
        A1["Mobile Browser / PWA (360px+)"]
        A2["Desktop Web"]
        A3["Camera / File Capture"]
    end

    subgraph FrontendApp ["Frontend Application (React 19 + Vite)"]
        B1["Tailwind CSS v4 (Light/Dark)"]
        B2["i18next (EN / HI / MR)"]
        B3["TanStack Query v5 + Zustand"]
        B4["SVG Bounding Box Projection"]
    end

    subgraph BackendAPI ["Application API Gateway (Node.js & Express)"]
        C1["JWT Authentication & RBAC"]
        C2["Multer Stream Processing"]
        C3["Grading Controller & Anti-Cheat Engine"]
        C4["Atomic Concurrency Engine ($inc Locks)"]
        C5["PDFKit Certificate Generator"]
        C6["node-qrcode Service"]
    end

    subgraph AIDeepLearning ["Deep Learning Service (FastAPI & PyTorch)"]
        D1["FastAPI Inference Server (Port 8000)"]
        D2["Fine-Tuned YOLO11n Engine (best.pt)"]
        D3["Multi-Class Bounding Box Extractor"]
        D4["Pixel Area / Caliber Estimator"]
    end

    subgraph DatabaseLayer ["Persistent Storage (MongoDB 8.0)"]
        E1[("Users Collection")]
        E2[("GradingReports Collection")]
        E3[("Certificates Collection")]
        E4[("Products Collection")]
        E5[("Orders Collection")]
    end

    ClientLayer --> FrontendApp
    FrontendApp -->|REST API / Multipart| BackendAPI
    BackendAPI -->|Axios HTTP POST /predict| AIDeepLearning
    BackendAPI -->|Mongoose ODM| DatabaseLayer
```

### 2.1 Technology Stack Matrix

| Tier | Component | Technology / Library | Version | Role in Architecture |
| :--- | :--- | :--- | :--- | :--- |
| **Frontend** | Framework | React | 19.0.0 | Concurrent React UI, `useActionState`, `useOptimistic` |
| | Build Tool | Vite | 6.x | Lightning-fast HMR and bundle optimization |
| | Styling | Tailwind CSS | 4.0 | Zero-runtime modern styling, dark/light theme support |
| | State Management | Zustand & TanStack Query | v5 | Client cache invalidation, optimistic updates, session state |
| | Localization | i18next & react-i18next | Latest | English, Hindi (हिन्दी), Marathi (मराठी) localization |
| | Icons | Lucide React | Latest | Clean, accessible agricultural and system icons |
| **Backend** | Runtime | Node.js | v20+ LTS | Asynchronous event-driven I/O engine |
| | Framework | Express.js | 4.21.x | RESTful API gateway, middleware pipeline |
| | Database ODM | Mongoose | 8.8.x | Schema modeling, indexes, atomic update operators |
| | Security | JWT & bcryptjs | Latest | Stateless authentication, role-based access control |
| | PDF Generation | PDFKit | Latest | Dynamic vector PDF quality certificates |
| | QR Engine | node-qrcode | Latest | High-error-correction (Level H) verification QR codes |
| **AI / ML** | Framework | FastAPI & Uvicorn | Latest | Asynchronous Python microservice (Port 8000) |
| | Neural Net | Ultralytics YOLO11n | v11 | 2-class object detection (Fresh vs. Rotten Tomato) |
| | Vision Library | OpenCV & Pillow | Latest | Image decoding, color space transformation, box extraction |
| **Database** | Database Engine | MongoDB Community | 8.0 / 7.0 | Document store for high write throughput and lot data |

---

## 3. Deep Learning Subsystem & Machine Learning Specifications

### 3.1 Model Architecture & Selection
The core computer vision engine utilizes **YOLO11n (Nano)**, the latest state-of-the-art single-stage object detector developed by Ultralytics. YOLO11n was selected over heavy backbones (YOLO11x, ResNet-101, EfficientDet) due to its optimal balance between mean Average Precision (mAP) and ultra-low latency, making it ideal for edge inference and low-cost cloud deployment.

- **Input Resolution:** $640 \times 640$ pixels
- **Model Parameters:** $\approx 2.6\text{M}$ weights (Weights file size: **5.47 MB**)
- **Target Classes:**
  - `0`: Fresh Tomato
  - `1`: Rotten Tomato / Defect

### 3.2 Dataset & Training Configuration
- **Dataset Composition:** Thousands of annotated tomato images captured under varying natural illumination, farm backgrounds, overlapping clusters, and varying degrees of rot/blemishes.
- **Data Augmentations:** Mosaic augmentation, random horizontal flips, hue-saturation-value (HSV) color shifts, and perspective scaling to ensure robustness against direct sunlight and outdoor mandi environments.
- **Hardware:** NVIDIA RTX Laptop GPU (CUDA acceleration).
- **Hyperparameters:**
  - Epochs: 50
  - Batch Size: 8
  - Optimizer: AdamW / SGD with cosine learning rate schedule
  - Initial Learning Rate: 0.01
  - IoU Threshold for NMS: 0.45
  - Confidence Threshold: 0.40

### 3.3 Test Set Evaluation Metrics

Evaluated on an independent, unseen test split:

| Evaluation Metric | Test Result |
| :--- | :--- |
| **Independent Test Images** | **774** |
| **Total Annotated Produce Instances** | **2,033** |
| **Overall Precision ($P$)** | **97.5%** |
| **Overall Recall ($R$)** | **96.5%** |
| **Mean Average Precision @ 50% IoU (mAP@50)** | **98.8%** |
| **Mean Average Precision @ 50-95% IoU (mAP@50-95)** | **95.4%** |
| **Average Inference Latency** | **$45 - 65\text{ ms}$ (GPU) / $250 - 350\text{ ms}$ (CPU)** |

### 3.4 Mathematical Grading Formulation

1. **Defect Percentage Calculation:**
   $$\text{Defect Rate } (\%) = \left( \frac{N_{\text{rotten}}}{N_{\text{fresh}} + N_{\text{rotten}}} \right) \times 100$$
   where $N_{\text{fresh}}$ and $N_{\text{rotten}}$ represent the count of distinct bounding boxes detected with confidence $\ge 0.40$.

2. **Caliber / Size Estimation via Bounding Box Area:**
   For each detected tomato bounding box $i = (x_{1i}, y_{1i}, x_{2i}, y_{2i})$:
   $$A_i = (x_{2i} - x_{1i}) \times (y_{2i} - y_{1i}) \quad (\text{pixels}^2)$$
   $$\bar{A} = \frac{1}{K} \sum_{i=1}^{K} A_i$$
   - **Small:** $\bar{A} < 10,000 \text{ px}^2$
   - **Medium:** $10,000 \le \bar{A} < 30,000 \text{ px}^2$
   - **Large:** $\bar{A} \ge 30,000 \text{ px}^2$

3. **AGMARK-Aligned Quality Tiering:**
   - **Grade A:** $\text{Defect Rate} < 10\%$ (Premium retail quality; zero severe rot)
   - **Grade B:** $10\% \le \text{Defect Rate} \le 25\%$ (Acceptable wholesale/commercial processing)
   - **Grade C:** $\text{Defect Rate} > 25\%$ (Discounted processing / puree tier)

4. **Zero-Produce Anti-Cheat Filter:**
   To prevent spoofing or fraudulent certificate generation (e.g., uploading selfies, empty baskets, or blank walls):
   $$\text{If } (N_{\text{fresh}} + N_{\text{rotten}}) = 0 \implies \text{Reject Transaction, Status 400 Bad Request}$$
   The system blocks certificate generation and displays bilingual user feedback: *"No tomatoes detected in the uploaded image. Please ensure your camera is pointed directly at harvested tomatoes."*

---

## 4. Database Schema & Data Models

The system runs on MongoDB with strict Mongoose schemas:

```mermaid
erDiagram
    USER ||--o{ GRADING_REPORT : generates
    USER ||--o{ CERTIFICATE : owns
    USER ||--o{ PRODUCT : lists
    USER ||--o{ ORDER : buys_or_sells
    GRADING_REPORT ||--|| CERTIFICATE : certifies
    CERTIFICATE ||--o{ PRODUCT : backs
    PRODUCT ||--o{ ORDER : contains

    USER {
        ObjectId _id PK
        string name
        string email
        string password
        string role "farmer | buyer"
        string location
        string phone
    }

    GRADING_REPORT {
        ObjectId _id PK
        ObjectId farmerId FK
        number total
        number healthy
        number defective
        number defectPercentage
        string grade "A | B | C"
        string averageSize "small | medium | large"
        number averageSizePixels
        string imageUrl
    }

    CERTIFICATE {
        ObjectId _id PK
        string certificateId UK "EM-UUID"
        ObjectId gradingReportId FK
        ObjectId farmerId FK
        string grade "A | B | C"
        number defectPercentage
        number totalCount
        string qrCodeUrl
        Date issuedAt
        Date expiresAt
    }

    PRODUCT {
        ObjectId _id PK
        ObjectId farmerId FK
        ObjectId certificateId FK
        string title
        string category
        number quantity "in kg"
        number pricePerKg "in INR"
        string grade "A | B | C"
        string status "available | sold | unlisted"
    }

    ORDER {
        ObjectId _id PK
        ObjectId buyerId FK
        ObjectId farmerId FK
        ObjectId productId FK
        number quantity
        number pricePerKg
        number totalAmount
        string status "pending | confirmed | rejected | completed | cancelled"
        string deliveryAddress
    }
```

---

## 5. High-Integrity Backend Engineering & Concurrency

### 5.1 Atomic Stock Reservation (Preventing Race Conditions)
In high-volume agricultural commerce, multiple buyers may attempt to buy from the same limited harvest lot simultaneously. Naive `find-then-update` implementations cause race conditions and negative inventory overselling. 

AgriGrade AI implements atomic database-level reservation using MongoDB's `$inc` operator with conditional matching:

```javascript
// Atomically reserve stock to prevent overselling
const product = await Product.findOneAndUpdate(
  {
    _id: productId,
    status: "available",
    quantity: { $gte: requestedQuantity }, // Guard condition
  },
  {
    $inc: { quantity: -requestedQuantity }, // Atomic decrement
  },
  { new: true }
);

if (!product) {
  return res.status(400).json({
    success: false,
    message: "Requested quantity exceeds available stock or product unavailable",
  });
}
```
If subsequent order validation fails or an unhandled exception occurs, an automatic compensating rollback increments the stock back atomically: `{ $inc: { quantity: requestedQuantity } }`.

### 5.2 Order Finite State Machine (FSM)
Orders transition strictly across documented deterministic states:
- `pending` $\rightarrow$ `confirmed` (Farmer accepts)
- `pending` $\rightarrow$ `rejected` (Farmer declines; auto stock rollback)
- `pending` $\rightarrow$ `cancelled` (Buyer cancels before acceptance; auto stock rollback)
- `confirmed` $\rightarrow$ `completed` (Fulfillment and delivery verified)

---

## 6. Digital Quality Certification & QR Verification

Every successful harvest scan produces an immutable Digital Quality Certificate:
1. **Unique Identification:** Formatted as `EM-XXXXXX` generated via cryptographically secure random bytes.
2. **High-Correction QR Code:** Encoded with Level `H` error correction ($30\%$ damage recovery) containing the public verification URL (`/verify/:certificateId`).
3. **Public Verifier Gateway:** Any buyer, transporter, or mandi inspector can scan the physical crate QR code using any smartphone camera (without logging in) to view real-time lot authenticity, defect breakdown, and high-resolution detection overlays.
4. **PDFKit Generation:** Server-side streaming generates a formal, printable A4 Quality Certificate with security borders, watermark, farmer coordinates, and machine learning metadata.

---

## 7. Frontend Engineering & Mobile-First UX

1. **React 19 & TypeScript Strict Mode:** Full type-safety across all network DTOs, Zod schema validation for user inputs, and elimination of runtime exceptions.
2. **Tri-Lingual Internationalization (i18n):** Complete localized dictionaries in English (`en`), Hindi (`hi`), and Marathi (`mr`). Toggling the language instantly switches landing pages, grading prompts, dashboard analytics, and error alerts.
3. **Mobile-First Responsive Design (360px+):** Engineered specifically for budget Android smartphones commonly used by Indian farmers:
   - Full-screen Camera Capture Modal with live viewport switching.
   - 44px minimum touch targets conforming to WCAG 2.2 accessibility.
   - Dynamic SVG detection overlay that scales proportionally across any mobile aspect ratio.
4. **Theme Resilience:** Full dark and light mode compatibility with CSS variable color tokens, preventing contrast clipping in bright outdoor sunlight.

---

## 8. Verification & Test Suite

The project includes an automated test harness covering frontend and backend contracts:
- **Test Runner:** Vitest + React Testing Library + Jest DOM
- **Test Status:** **22 Passed / 22 Tests Passing (100%)**
- **Test Categories:**
  - JWT Auth Flow & Role Validation
  - Order State Machine Transitions & Invariant Protection
  - Zero-Produce Anti-Cheat Rejection Logic
  - Responsive Viewport Layout Integrity (360px, 768px, 1280px)
  - Multilingual Translation Key Parity across `en.json`, `hi.json`, `mr.json`

---

## 9. Master AI Prompts for Report Writing & Presentation

Use the following tailored prompts in Claude, ChatGPT, or Gemini to generate specific chapters, slide decks, and defense notes.

### Prompt 1: Comprehensive Literature Review & Background Chapter
```text
Act as a Professor in Computer Science and Agricultural Engineering. Write an academic Literature Survey and Background chapter (approx. 2000 words) for a final-year engineering thesis titled: "AI-Powered E-Mandi: Automated Fruit Quality Grading and Decentralized Trade Platform". 

Cover the following sections in depth with formal IEEE citations style:
1. Overview of Indian Agricultural Marketing (APMC Acts, role of middlemen/arhatiyas, price spread, and post-harvest supply chain inefficiencies).
2. Evolution of Computer Vision in Agriculture (from traditional image processing like Otsu thresholding, Color Histograms, and SVMs to Deep Learning CNNs like Faster R-CNN, SSD, and YOLO).
3. Comparative Analysis of YOLO Versions (YOLOv5 vs YOLOv8 vs YOLO11 for edge agricultural applications).
4. Digital Trust and Certification Mechanisms (QR verification, digital passports for perishables, and traceability).
5. Research Gaps Identified and how the proposed YOLO11n + React 19 + Node.js architecture fills these gaps.
```

### Prompt 2: Machine Learning Methodology & Training Chapter
```text
Act as a Senior Machine Learning Research Scientist. Write a detailed Methodology Chapter (approx. 2500 words) explaining the AI subsystem of the "AI-Powered E-Mandi (AgriGrade AI)" project.

Include:
1. Dataset Description: Dual-class tomato dataset (Fresh Tomato, Rotten Tomato) under variable illumination, occlusion, and field clutter.
2. YOLO11n Architecture: Explain the backbone, neck (PAN-FPN), and anchor-free detection head of YOLO11n. Detail why the 2.6M parameter footprint is optimal for real-time inference.
3. Training Pipeline: 50 epochs, batch size 8, AdamW optimizer, cosine annealing learning rate, mosaic augmentations, and loss functions (CIoU bounding box loss + DFL + BCE classification loss).
4. Quantitative Evaluation: Analyze the test results (774 test images, 2,033 instances, 97.5% Precision, 96.5% Recall, 98.8% mAP@50, 95.4% mAP@50-95). Include confusion matrix analysis and precision-recall curves.
5. Mathematical Formulations: Write out equations for Defect Rate Percentage, Caliber/Area estimation, and AGMARK Tier Allocation.
6. Edge Deployment and Anti-Cheat Safeguards: Explain how the FastAPI microservice filters non-produce images and prevents counterfeit grading.
```

### Prompt 3: System Design & Implementation Chapter
```text
Act as a Principal Software Architect. Write the System Design and Software Architecture Chapter (approx. 2500 words) for the "AI-Powered E-Mandi" capstone project.

Detail:
1. Microservices Architecture: Decoupling of React 19 frontend, Node.js/Express API gateway, MongoDB database, and FastAPI YOLO11n inference engine. Include communication protocols (REST, multipart streaming).
2. Database Schema Design: Document the Mongoose models (User, Product, Order, GradingReport, Certificate) with data integrity constraints.
3. Concurrency and Race Condition Mitigation: Explain why naive find-then-update fails during simultaneous checkouts, and detail the atomic MongoDB findOneAndUpdate with $inc reservation locks and compensating rollback mechanisms.
4. Security & Authentication: JWT with HttpOnly cookies/bearer tokens, bcrypt password hashing, and Role-Based Access Control (Farmer vs. Buyer).
5. Digital Certificate & QR Architecture: Step-by-step pipeline from YOLO bounding boxes -> MongoDB GradingReport -> UUID Certificate ID -> Level-H QR code generation -> PDFKit vector document rendering.
```

### Prompt 4: Viva Voce & Oral Defense Q&A Preparation
```text
Act as an External University Examiner conducting the final viva voce defense for an AI/Full-Stack Engineering Capstone Project: "AI-Powered E-Mandi". 

Provide a list of the 20 toughest, most critical technical questions you would ask the student, divided into 4 categories:
1. Computer Vision & YOLO11n (e.g., handling false positives on shiny tomatoes, why YOLO11 over YOLOv8, mAP calculation).
2. Backend & Concurrency (e.g., handling 1000 concurrent buyers attempting to buy 100kg lot, transaction rollbacks, PDF generation overhead).
3. System Real-World Feasibility (e.g., farmer camera quality variations, lack of internet in fields, physical tampering of produce after scan).
4. Frontend & Accessibility (e.g., multilingual state synchronization, rendering 60fps bounding boxes on low-end Android browsers).

For each question, provide an exemplary, high-scoring model answer that demonstrates deep architectural mastery.
```

### Prompt 5: 15-Slide Presentation Deck Outline
```text
Create a comprehensive, slide-by-slide presentation deck script (15 slides) for the final Capstone Project Presentation of "AI-Powered E-Mandi (AgriGrade AI)".

For each slide, provide:
- Slide Title
- Visual Layout & Diagram Recommendation (e.g., flowchart, split comparison, metrics table)
- Bullet Points (concise, high-impact)
- Speaker Script (exact 60-90 second spoken remarks for the presenter)

Slide Sequence:
1. Title & Team
2. The Problem: The Mandi Middleman Crisis
3. The Proposed Solution: AgriGrade AI
4. End-to-End System Architecture
5. The Deep Learning Engine: YOLO11n Fine-Tuning
6. Model Performance & Evaluation Metrics (98.8% mAP@50)
7. Anti-Cheat & Quality Grading Pipeline
8. Tamper-Proof Digital Certificates & Public QR Verification
9. The Marketplace: Atomic Inventory & Order State Machine
10. Multilingual Accessibility & Mobile-First UI (360px+)
11. Live Workflow Demonstration (Farmer scan to Buyer checkout)
12. Security, Integrity & Concurrency Control
13. Impact Analysis & Socio-Economic Benefits for Smallholder Farmers
14. Future Roadmap (Hyperspectral imaging, IoT weighing scales, UPI escrow integration)
15. Conclusion & Q&A
```

---

## 10. Conclusion & Future Scope

AgriGrade AI demonstrates that cutting-edge computer vision (YOLO11n) can be seamlessly synthesized with production-grade web technologies (React 19, Node.js, FastAPI, MongoDB) to solve one of the most pressing socio-economic challenges in developing economies: fair, transparent agricultural commerce.

### Future Enhancements:
1. **Hyperspectral & Shelf-Life Estimation:** Incorporating NIR (Near-Infrared) sensors or multi-spectral cameras to detect internal decay, acidity, and Brix (sugar) content.
2. **Escrow Smart Contracts / Automated UPI Mandates:** Holding buyer funds in escrow upon order confirmation and auto-releasing payments upon QR scan at delivery.
3. **Offline-First PWA with ONNX Web Runtime:** Running YOLO11n quantised (`int8`) directly inside the mobile browser using WebAssembly/WebGPU for zero-connectivity farm scans.
4. **Logistics & Cold-Chain Integration:** Connecting certified produce lots directly with local refrigerated transport aggregators.
