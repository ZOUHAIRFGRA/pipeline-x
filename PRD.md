## Product Requirements Document (PRD): Pipeline-X

**Product Name:** Pipeline-X
**Document Version:** 2.0
**Target Environment:** Local development and Dockerized sandbox
**Primary Goal:** Deliver an end-to-end MLOps pipeline that sanitizes dirty enterprise data, detects leakage, trains baseline models, tracks experiments, and exposes a prediction API.

### 1. Product Vision

Pipeline-X is a lightweight MLOps starter project designed to transform a corrupted tabular dataset into a deployable machine learning inference service. The system must ingest noisy enterprise-style data, repair structural issues, detect and remove leakage, train benchmark models, log the experiment to MLflow, and expose the selected model through a FastAPI endpoint.

The product is intended for:
- Data scientists and data engineers who want a reusable baseline pipeline.
- Software engineers evaluating ML engineering fundamentals.
- Portfolio or interview cases where clean system design, defensive coding, and practical MLOps workflows matter.

### 2. Problem Statement

Raw enterprise datasets commonly contain missing values, mixed-type fields, malformed numeric strings, index-like identifiers, and leakage artifacts that can inflate evaluation metrics. Without automated sanitization and validation, model training can produce misleading results and unsafe predictions.

Pipeline-X addresses this by providing an automated pipeline that:
1. creates realistic dirty data for testing,
2. sanitizes and normalizes the data,
3. removes leakage before training,
4. logs and compares model runs,
5. serves the best model via API.

### 3. Users and Personas

#### 3.1 Data Scientist
Needs a fast way to preprocess dirty data and compare baseline models without manual debugging.

#### 3.2 Data Engineer
Needs a repeatable, modular pipeline that can be orchestrated, tracked, and extended.

#### 3.3 Technical Reviewer / Hiring Manager
Needs to evaluate architecture quality, MLOps understanding, and implementation discipline.

### 4. Scope

#### In Scope
- Dirty data generation for testing
- Automated data cleaning and type normalization
- Feature leakage detection and removal
- Baseline model training with MLflow tracking
- Model artifact persistence
- FastAPI deployment for inference
- Docker Compose-based local execution

#### Out of Scope
- Full production-scale distributed training
- Real-time streaming data pipelines
- AutoML orchestration
- Multi-cloud deployment
- User auth / RBAC / production security hardening

### 5. Functional Requirements

## Epic 1: Dirty Data Generation

### User Story
As a developer, I want a generator that produces realistic dirty datasets so that I can validate the pipeline against common enterprise data issues.

### Requirements
- The system shall provide a standalone data-generation script.
- It shall create a tabular dataset from a clean reference dataset such as California Housing or Bank Churn.
- It shall inject missing values into at least 10% of numeric columns.
- It shall corrupt 5% of numeric values by converting them to string-like values such as `"145.0"`, `"1,four"`, or `"N/A"`.
- It shall append an identifier column such as `customer_id` or `transaction_id` whose values are monotonically increasing and aligned with row index.
- It shall append a leakage feature derived from the target variable, such as a future or computed value strongly correlated with the target.
- The generation logic shall be deterministic when a seed is provided.

### Acceptance Criteria
- Given a clean dataset, the generated dataset contains missing values, mixed types, leaked identifier columns, and target-derived leakage columns.
- The generated data can be saved as a CSV for pipeline ingestion.
- Running the generator with the same seed yields identical output.

## Epic 2: Data Sanitization Engine

### User Story
As a pipeline operator, I want automatic data cleaning so that malformed data can be converted into a valid training dataset without manual intervention.

### Requirements
- The cleaner shall read a raw dataset and identify numeric, categorical, and malformed fields.
- For each column, the cleaner shall attempt numeric coercion using `pd.to_numeric(errors='coerce')`.
- If numeric conversion fails, the cleaner shall apply a regex-based normalization routine to remove non-numeric separators, alphabetic suffixes, and common formatting noise before recasting.
- Missing numeric values shall be imputed using median values per column.
- Missing categorical values shall be imputed using mode values per column.
- The cleaner shall produce a sanitized dataframe ready for model training.
- The cleaner shall be reusable by both the training pipeline and the inference endpoint.

### Acceptance Criteria
- A column with values like `"1,234"`, `"2.5"`, and `"N/A"` is converted into numeric values with missing entries handled correctly.
- Numeric missing values are filled using column medians.
- Categorical missing values are filled using the most common category.
- The same cleaning function is called in both pipeline training and API inference.

## Epic 3: Leakage Detection and Validation

### User Story
As a model trainer, I want leakage checks before training so that the model cannot cheat via IDs or temporally correlated features.

### Requirements
- The validator shall compute a feature-to-target correlation matrix for the sanitized dataset.
- Any feature with absolute Pearson correlation above 0.95 to the target shall be flagged as leakage and dropped.
- Any column whose name matches a known ID pattern such as `(?i).*id.*` shall be removed before training.
- The validator shall also detect obvious target leakage columns based on near-duplicate or derived relationships when feasible.
- The validator shall output a list of dropped features and the reason for each drop.

### Acceptance Criteria
- Injected `customer_id`/`transaction_id` columns are removed.
- Artificial future-derived leakage columns are removed.
- Features with a correlation above 0.95 are removed before model fitting.
- The final training dataset excludes all leakage variables and can be logged for traceability.

## Epic 4: Model Training and Experiment Tracking

### User Story
As a data scientist, I want reproducible model training with artifact tracking so that I can compare runs and select the best model.

### Requirements
- The training pipeline shall train at least two baseline models: one Random Forest model and one XGBoost model.
- The model type shall adapt to the target type: classification models for binary/multiclass labels and regression models for continuous targets.
- Each training run shall begin with an MLflow run context.
- The system shall log:
  - model name
  - model parameters
  - evaluation metrics
  - train/test split metadata
  - data sanitization metadata
  - artifact path
- The system shall save the trained model object to MLflow as a serialized artifact.
- The system shall choose the best model based on a clearly defined metric:
  - classification: highest F1 score
  - regression: lowest RMSE
- If the metric is tied, the system shall break ties using lower model complexity or the most recent run timestamp.

### Acceptance Criteria
- The system creates a valid MLflow experiment run for each training execution.
- Model parameters and evaluation results are stored in MLflow.
- The best-performing artifact is identified and saved.
- The pipeline does not crash if one model fails to train; the remaining model should still be evaluated if possible.

## Epic 5: API Deployment

### User Story
As a consumer of the model, I want a real-time inference endpoint so that I can send clean input data and receive predictions.

### Requirements
- The project shall include a FastAPI application.
- On startup, the API shall load the latest best-performing model artifact from the local MLflow registry.
- The `/predict` endpoint shall accept a JSON payload.
- The received data must be sanitized using the same cleaning logic as training before prediction.
- The API shall validate input shape and return clear errors for missing or malformed fields.
- The API shall return a prediction result in a consistent JSON schema.
- The endpoint shall include health/readiness routes for operational validation.

### Acceptance Criteria
- A valid JSON payload produces a prediction within the latency target.
- The API applies the same sanitization pipeline as training.
- Invalid payloads return a clear 4xx error response.
- The service starts successfully with Docker Compose.

### API Contract

#### POST /predict
Request body:
```json
{
  "features": {
    "feature_1": 123.4,
    "feature_2": "5,000",
    "feature_3": null,
    "feature_4": "yes"
  }
}
```

Response:
```json
{
  "prediction": 1,
  "model_name": "random_forest",
  "status": "success"
}
```

Error response:
```json
{
  "detail": "Missing required feature: feature_2"
}
```

### 6. Non-Functional Requirements

#### 6.1 Modularity
- The project shall be organized into independent modules for:
  - data generation
  - cleaning
  - validation
  - training
  - serving
  - configuration

#### 6.2 Containerization
- The system shall run locally using a single command:
  - `docker-compose up --build`
- The stack shall include:
  - Python application
  - MLflow backend
  - supporting volumes and network configuration

#### 6.3 Performance
- Sanitization and validation for a 100,000-row dataset shall complete within 5 seconds on standard local hardware in the benchmark environment.
- The `/predict` endpoint shall return a response in under 200 milliseconds for a single inference request under normal local conditions.

#### 6.4 Reproducibility
- Model training shall support seeding for deterministic runs where practical.
- MLflow run metadata shall include dataset name, version, and pipeline configuration.

#### 6.5 Reliability
- The app shall fail gracefully with informative errors for malformed input, missing model artifacts, or invalid dataset structures.

### 7. Success Metrics (KPIs)

- Pipeline completion rate: 100% successful end-to-end training runs on the sample dataset without fatal exceptions.
- Leakage prevention: 100% of injected ID and leakage columns are removed before training.
- Model tracking: 100% of training runs are logged to MLflow with measurable parameters and results.
- Prediction latency: 95th percentile response time for `/predict` is under 200 ms.
- Container readiness: the stack starts successfully with Docker Compose in a clean local environment.

### 8. Technical Stack

- Python 3.11+
- Pandas, NumPy
- Scikit-Learn
- XGBoost
- MLflow
- FastAPI
- Uvicorn
- Docker, Docker Compose

### 9. System Architecture

The system will have the following execution flow:
1. Generate dirty dataset
2. Load dataset into cleaning pipeline
3. Normalize and impute missing values
4. Validate and drop leakage features
5. Train baseline models
6. Log runs and artifacts to MLflow
7. Select best model
8. Serve model via FastAPI

### 10. Risks and Assumptions

#### Risks
- Hidden leakage may not be captured by simple correlation rules.
- Using a single threshold for leakage detection may over-remove valid features.
- Local Docker execution may vary across developer machines.

#### Assumptions
- The problem is based on tabular machine learning rather than unstructured data.
- The target dataset is not extremely high-dimensional.
- Local sandbox deployment is sufficient for demonstrating the MLOps pipeline.

### 11. Definition of Done

The feature is complete when:
- the dirty data generator works,
- cleaning and validation are automated,
- model training and MLflow logging run successfully,
- the selected model is served through FastAPI,
- the full stack runs via Docker Compose,
- the project includes clear modular structure and basic test coverage.

### 12. MVP Recommendation

The initial MVP should prioritize:
1. dirty data generation,
2. cleaning,
3. leakage validation,
4. baseline model training,
5. MLflow tracking,
6. a single `/predict` endpoint,
7. Docker deployment.

This keeps the project realistic, demo-friendly, and easy to evaluate without overengineering beyond the interview or portfolio scope.
