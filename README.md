# Breast Cancer Detection System (SVM + MLOps)

A complete end-to-end Machine Learning project designed to classify breast cancer cases using the **Support Vector Machine (SVM)** algorithm. This project follows **MLOps** best practices to ensure the model is trackable, reproducible, and accessible via a real-time API.

## Key Features
*   **AI Model:** SVM with RBF Kernel (Achieved >95% Accuracy).
*   **Experiment Tracking:** Logged parameters, metrics, and models using **MLflow**.
*   **API Service:** Built with **FastAPI** for high-performance real-time predictions.
*   **Ready for DevOps:** Organized folder structure suitable for Docker and CI/CD pipelines.

## Project Setup & Usage

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the Model:**
   Run the training script to generate the model and log to MLflow:
   ```bash
   python train_svm.py
   ```

3. **Run the API:**
   Launch the FastAPI server:
   ```bash
   uvicorn main:app --reload
   ```

4. **Test the Model:**
   Access the interactive API documentation at:
   `http://127.0.0`

---
*Developed as part of an end-to-end MLOps A-Z implementation.*
