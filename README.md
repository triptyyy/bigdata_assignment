# STW7082CEM: Large-Scale Hospitality Review Analytics and Guest Satisfaction Classification

**Student:** Tripti Malla  
**Module:** STW7082CEM Big Data Management and Data Visualisation (September Intake 2026)  
**Institution:** Softwarica College of IT & E-Commerce / Coventry University  
**Module Leader:** Mr. Siddhartha Neupane  

## Dataset
- Source: [515K Hotel Reviews Data in Europe (Kaggle)](https://www.kaggle.com/datasets/jiashenliu/515k-hotel-reviews-data-in-europe)
- File: `Hotel_Reviews.csv` (515,738 raw rows, 515,212 cleaned rows, 17 columns, 227.12 MB)
- Single ML Task: Binary Classification (`high_satisfaction = 1` when `Reviewer_Score >= 9.0`)

## Folder Structure
- `src/`: End-to-end PySpark 3.5.3 script (`run_pipeline.py`), 6-stage Jupyter notebook (`hospitality_review_classification.ipynb`), and local device evidence helper (`capture_tripti_local_evidence.py`).
- `data/`: Raw dataset download instructions (`raw/DATASET_README.txt`) and programmatic quality audit (`processed/data_quality_audit.json`).
- `results/`: Executed PySpark console log (`execution_log.txt`), 4-model comparison metrics, confusion matrices, ROC curves, feature importances, city diagnostics, and ablation results.
- `tableau/`: Tableau Public workbook (`Hospitality_Review_Analytics_Tripti_Malla.twb`), 15 Spark SQL CSV exports (`tableau_exports/`), and `Tableau_Visualisations_Guide.docx`.
- `figures/`: System architecture, execution evidence cards, 15 Tableau chart previews, 3 dashboards, and 4 ML diagnostic plots.
- `report/`: Final Coventry APA 7 report (`Tripti_Malla_STW7082CEM.docx` & `.pdf`) and 1-page proposal (`Tripti_Malla_STW7082CEM_Proposal.docx` & `.pdf`).

## Reproducing Results
1. Place `Hotel_Reviews.csv` inside `data/raw/`.
2. Install dependencies: `pip install -r requirements.txt`.
3. Run the PySpark pipeline: `python3 src/run_pipeline.py`.
4. Open `tableau/Hospitality_Review_Analytics_Tripti_Malla.twb` in Tableau Public Desktop.
