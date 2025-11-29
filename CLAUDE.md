# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This repository contains code for a machine learning competition focused on predicting bookmark counts for web novels from the "小説家になろう" (Let's Become a Novelist) platform. The task is a 5-class classification problem to predict the popularity level of novels based on their attributes like title, author, genre, story description, etc.

This competition is based on a previous Nishika competition from 2021 but uses updated 2025 data and has some differences in the available features.

## Common Commands

### Docker Environment

```bash
# Build and start the Docker environment
docker compose up -d

# Access the container
docker compose exec app bash

# Start Jupyter Lab (from within the container)
jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root
```

### Development Commands

```bash
# List all available commands
make help

# Format code with ruff
make format

# Run linting checks
make lint

# Check GPU availability
make gpu-check

# Clean temporary files and caches
make clean
```

### Python Package Management

```bash
# Add packages
uv add <package-name>

# Add development packages
uv add --dev <package-name>

# Synchronize dependencies
uv sync
```

## Code Structure and Architecture

### Project Organization

- **notebooks/**: Contains Jupyter notebooks for experimentation
  - `first_EDA.ipynb`: Initial exploratory data analysis and baseline model
  - `EDA_experiments.ipynb`: Additional exploratory analysis experiments
  - `LLM_sample.ipynb`: Sample implementation using LLMs
  - `check_gpu.ipynb`: Notebook to verify GPU availability

- **inputs/**: Dataset files
  - `train.csv`: Training data with target variable
  - `test.csv`: Test data for predictions
  - `sample_submission.csv`: Example submission format
  - `narou_competition/`: Resources from past competitions
    - `past_competition_solutions_report.md`: Detailed analysis of top solutions from the 2021 competition
    - `competition_comparison_and_insights.md`: Comparison between 2021 and 2025 competitions

- **src/**: Source code modules (to be developed)
  - `data/`: Data processing modules
  - `features/`: Feature engineering code
  - `models/`: Model implementation
  - `utils/`: Utility functions
  - `check_gpu.py`: Script to verify GPU availability

- **outputs/**: Directory for generated outputs
  - `submissions/`: Generated submission files
  - `models/`: Saved model artifacts

### Workflow Pattern

The typical ML workflow for this project follows these steps:

1. **Data Loading & Exploration**: Load the training and test data, explore distributions and correlations
2. **Feature Engineering**: 
   - Create text-based features from titles, descriptions
   - Extract temporal features from update dates
   - Generate flags for popular keywords (e.g., '異世界', '転生', '最強')
   - Calculate genre-specific popularity metrics
   - Pay special attention to genres 101 (異世界〔恋愛〕) and 201 (ハイファンタジー) which have shown unique patterns

3. **Model Training**:
   - Use LightGBM as the primary model (best performer so far)
   - Consider CatBoost for final ensemble (better performance than XGBoost in this domain)
   - BERT embeddings for text features (cl-tohoku/bert-base-japanese-v2 or cl-tohoku/bert-base-japanese-char recommended)
   - Hyperparameter tuning to optimize LogLoss
   - Handle class imbalance (prevalent in this dataset)
   - Consider separate models for specific genres (e.g., genre 101)

4. **Evaluation**:
   - Multi-class Log Loss evaluation
   - Track performance compared to baseline
   - Use random k-fold cross-validation (no time-based split needed as datasets are randomly sampled)

5. **Prediction & Submission**:
   - Generate predictions on test data
   - Format according to sample submission

## Development Guidelines

- Code formatting is handled by ruff (configured in pyproject.toml)
- Use the project structure to organize new code (data, features, models, utils)
- Run GPU checks before training complex models with `make gpu-check`
- Experiment in notebooks, but extract reusable components to the src directory
- Log significant findings in the README.md file under the Logs section

## Key Findings from EDA

### Time Series Analysis

Analysis in `EDA_experiments.ipynb` revealed important characteristics of the dataset split:

- The train and test datasets do **not** have a chronological split
- Test data appears to be randomly sampled from the same distribution as train data
- There is significant overlap in the time periods covered by both datasets
- The appropriate validation strategy is random k-fold cross-validation rather than time-based splitting

### Writer (Author) Analysis

Examination of writer-related patterns revealed:

- Most writers have only one work in the dataset, but a small number of prolific writers have many works
- There is significant writer overlap between train and test datasets
- Writers show varying levels of quality consistency in their works
- Many writers specialize in specific genres (high genre concentration)
- Writer characteristics can be clustered into distinct profiles based on productivity, quality, and genre focus

### Length Analysis

Analysis of the `length` feature showed strong predictive power:

- Length has a positive correlation with bookmark class (correlation coefficient ~0.4)
- Longer works tend to be classified in higher bookmark classes
- Even using length as a single feature provides reasonable prediction performance (LogLoss ~1.06)
- Serial works (noveltype=1) are generally longer and receive higher bookmark ratings than short stories
- Log-transformed length (`length_log`) shows more normally distributed values and better correlation with target

### Genre Analysis

Genres show distinct popularity patterns:

- Genre 101 (異世界恋愛) demonstrates exceptionally high bookmark ratings
- Genre 201 (ハイファンタジー) also shows above-average popularity
- Genre alone has reasonable predictive power (LogLoss ~1.1)
- Combining genre and length improves prediction significantly (LogLoss ~0.9)
- Different genres have different characteristic length distributions

## Important Insights from Previous Competitions

### Key Feature Engineering Approaches

1. **Text Processing**:
   - BERT embeddings (cl-tohoku/bert-base-japanese-v2 recommended)
   - Genre-specific BERT models (especially for genres 101 and 201)
   - Title length as a separate feature
   - Keywords clustering and flagging popular keywords

2. **Temporal Features**:
   - Days since last update (`general_lastup`)
   - Update recency binning

3. **Length Features**:
   - Log-transformed length (`length_log`)
   - Length binning into categories (short/medium/long)

4. **Genre-related**:
   - Genre target encoding
   - Genre popularity scores
   - Special handling for genre 101 (異世界〔恋愛〕) which shows unique patterns

### Key Differences from 2021 Competition

1. **Missing Features in 2025 Data**:
   - `userid` (previously the most important feature)
   - `general_firstup` (initial publication date)
   - `end` (completion status)
   - Content flags (`istensei`, `istenni`, etc.)

2. **New Features in 2025 Data**:
   - `general_lastup` (last update date)
   - `length` (novel length in characters)

3. **Implementation Strategies**:
   - Focus on text features and genre-specific modeling to compensate for the lack of user information
   - Leverage `length` and `general_lastup` features effectively
   - Consider ensemble of LightGBM and CatBoost with BERT embeddings
   - Use random k-fold cross-validation rather than time-based validation
   - Consider writer-related features where possible, despite lacking the `userid` field