# 🛒 E-commerce ML System: Fraud Detection, Recommendation & Performance Benchmarking

## 📌 Overview

This project implements an end-to-end **machine learning system for e-commerce**, combining:

* 💳 **Fraud Detection** — classify whether a transaction is fraudulent
* 🛒 **Product Recommendation** — suggest relevant products to users
* ⚡ **Performance Benchmarking** — measure API latency and throughput

The system is deployed using **FastAPI** and can be containerized with **Docker**, simulating a real-world production ML service.

---

## 🎯 Objectives

This project demonstrates:

* Building ML models for business use cases
* Deploying models as APIs using FastAPI
* Designing a clean, production-style ML system
* Measuring system performance (latency & throughput)
* Understanding trade-offs between speed and scalability

---

## 🧠 System Architecture

```text
User Input → FastAPI API → Model Inference → Response
                         ↑
                  Benchmarking Layer
```

---

## 🧩 Components

### 💳 Fraud Detection

Predicts whether a transaction is fraudulent based on:

* transaction amount
* account age
* number of previous transactions
* device and location
* behavioral signals (failed logins, etc.)

**Model:** Random Forest (scikit-learn)

**Example Output:**

```json
{
  "fraud": 1,
  "probability": 0.91
}
```

---

### 🛒 Product Recommendation

Recommends products based on user profile:

* preferred category
* average order value
* behavioral preferences

**Approach:** Content-based recommendation

**Example Output:**

```json
{
  "recommendations": [
    "Gaming Mouse",
    "Mechanical Keyboard",
    "Wireless Headphones"
  ]
}
```

---

### ⚡ Performance Benchmarking

The system includes tools to evaluate:

* **Latency** → time per request
* **Throughput** → requests per second
* **Load behavior** → performance under concurrent traffic

---

## 📁 Project Structure

```text
ecommerce-ml-system/
│
├── app/
│   ├── main.py
│   ├── fraud.py
│   └── recommender.py
│
├── src/
│   ├── train_fraud.py
│   ├── train_recommender.py
│   └── train_all.py
│
├── benchmark/
│   ├── latency_test.py
│   ├── load_test.py
│   └── batch_test.py
│
├── data/
├── models/
│
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone <https://github.com/Metanat-Saadat-Rouhi/ecommerce-ml-system>
cd ecommerce-ml-system
```

---

### 2. Create virtual environment

#### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

#### Mac/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

---

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 Training the Models

Run:

```bash
python -m src.train_all
```

This will:

* generate synthetic fraud dataset
* build product catalog
* train both models
* save them to:

```text
models/fraud_pipeline.joblib
models/recommender_bundle.joblib
```

---

## 🌐 Running the API

Start the server:

```bash
uvicorn app.main:app --reload
```

Open in browser:

```text
http://127.0.0.1:8000/docs
```

---

## 🔍 API Endpoints

### Health Check

```text
GET /health
```

---

### Fraud Prediction

```text
POST /fraud/predict
```

Example input:

```json
{
  "amount": 2500,
  "account_age_days": 5,
  "num_prev_transactions": 2,
  "is_international": 1,
  "device": "mobile",
  "country": "US",
  "failed_logins": 3,
  "card_type": "prepaid"
}
```

---

### Product Recommendation

```text
POST /recommend
```

Example input:

```json
{
  "age": 28,
  "avg_order_value": 120,
  "preferred_category": "electronics",
  "country": "DE",
  "favorite_tag": "gaming"
}
```

---

## ⚡ Benchmarking

### Latency (single request)

```bash
python benchmark/latency_test.py --endpoint fraud --runs 50
```

---

### Load (parallel requests)

```bash
python benchmark/load_test.py --endpoint fraud --requests 100 --workers 10
```

---

### Batch / scaling

```bash
python benchmark/batch_test.py --endpoint fraud --batch_sizes 1 8 32 64
```

---

## 📊 Performance Results

### 💳 Fraud Detection API

#### 🔹 Latency

* Average latency: **103.14 ms**
* Median latency: **102.20 ms**
* Minimum latency: **81.39 ms**
* Maximum latency: **220.75 ms**

👉 A single prediction request completes in approximately **0.1 seconds**.

---

#### 🔹 Throughput

* Requests: **100**
* Workers: **10**
* Total time: **2.99 seconds**
* Throughput: **33.47 requests/sec**

👉 The system can handle ~33 requests per second under concurrent load.

---

## 🧠 Observations

* Latency is stable (average ≈ median)
* Occasional spikes are expected in local environments
* System handles concurrent requests effectively
* Fraud endpoint is slightly heavier due to feature processing

---

## ⚠️ Notes

* Benchmarks were run on a **local machine (CPU only)**
* Performance can improve with:

  * GPU acceleration
  * multiple workers
  * production deployment (Docker + Gunicorn)

---

## 🐳 Docker

### Build

```bash
docker build -t ecommerce-ml .
```

### Run

```bash
docker run -p 8000:8000 ecommerce-ml
```

---

## 🧠 What This Project Demonstrates

* End-to-end ML system design
* API-based model deployment
* Real-world use cases (fraud + recommendation)
* Performance benchmarking and analysis
* Production-ready project structure

---

## 🏁 Summary

This project demonstrates how to:

* build ML models
* deploy them as APIs
* evaluate real-world performance

Bridging the gap between **machine learning and production systems**.

---

## 👤 Author

Metanat Saadat Rouhi
