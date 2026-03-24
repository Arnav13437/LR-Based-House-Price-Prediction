# House Price Predictor 🏠

A beginner-friendly Machine Learning project that predicts house prices based on size, bedrooms, and age using a **Linear Regression** model. The project includes both a command-line script that analyzes the data and generates performance plots, and a web-based interactive frontend built with **Streamlit**.

## Features
- **main.py**: Core script that trains the Linear Regression model, makes a terminal-based prediction, and exports a scatter plot of predicted vs actual prices to `predictions_vs_actual.png`.
- **frontend.py**: A clean, interactive web application where users can adjust house details dynamically using sliders and get instant price predictions.

## Setup Instructions

1. **Create a Virtual Environment**:
   ```bash
   python -m venv .venv
   ```

2. **Activate the Virtual Environment**:
   - Windows:
     ```bash
     .\.venv\Scripts\activate
     ```
   - Mac/Linux:
     ```bash
     source .venv/bin/activate
     ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## How to Run

### Command-Line Execution
To view the terminal logs, analyze the dataset, and output the model accuracy/performance:
```bash
python main.py
```

### Streamlit Web Application
To run the interactive web interface on your `localhost`:
```bash
streamlit run frontend.py
```

well,enjoy the ml project
