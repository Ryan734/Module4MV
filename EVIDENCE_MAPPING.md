# Evidence Mapping Against the Multiverse Learning Outcomes

**Project:** Machine Failure Risk Prediction Using Supervised Machine Learning

**Dataset:** UCI AI4I 2020 Predictive Maintenance Dataset

**Purpose:** To demonstrate how the machine learning prototype meets the technical, business, ethical and professional requirements of Module 4.

## LO1 — K6: Machine Learning Lifecycle and Business Value

The project addresses the business challenge of identifying machine operating conditions associated with equipment failure. In a manufacturing environment, effective identification of potentially problematic operating conditions could support maintenance investigations and reduce uncertainty when prioritising engineering attention.

The project followed a structured machine learning lifecycle covering problem definition, data investigation, feature selection, preprocessing, model development, evaluation, testing and proposed deployment.

Three models were compared: a Dummy Classifier, Logistic Regression and Random Forest. The Dummy Classifier provided a no-skill baseline, demonstrating that accuracy alone was insufficient because only 3.39% of the observations represented failures.

Random Forest was selected because it achieved the highest validation average precision (0.6776), compared with Logistic Regression (0.3083) and the Dummy Classifier (0.0340).

A relatively straightforward supervised classification approach was prioritised over more complex solutions because the dataset provided labelled failure observations but did not provide sufficient information for validated forecasting of time until failure.

**Supporting evidence:** Dataset inspection, model comparison results, lifecycle explanation and threshold evaluation.

## LO2 — K24: System Design, Requirements and Compliance

The proposed solution uses six approved operational inputs: product type, air temperature, process temperature, rotational speed, torque and tool wear.

Feature selection uses an explicit allow-list to exclude the target, failure-mode indicators and identifiers that could introduce leakage or weaken generalisation.

Numerical inputs are processed using median imputation and standardisation, while the categorical product type is handled using one-hot encoding. These transformations are incorporated into scikit-learn pipelines to ensure consistent processing between training and prediction.

The prototype includes command-line input validation and a saved Random Forest prediction pipeline.

A future integration design proposes a read-only data flow from sensor exports or a Computerised Maintenance Management System (CMMS), through validation and classification, to an advisory result reviewed by a maintenance engineer.

Access controls, model version tracking, secure logging, change approval and rollback arrangements are proposed for any future deployment. These controls have not been implemented as a production system.

**Supporting evidence:** `src/schema.py`, `src/train.py`, `src/predict.py`, prediction screenshots, validation tests and `DEPLOYMENT_MONITORING_PLAN.md`.

## LO3 — S4: Implementation, Testing and Debugging

The prototype was implemented using Python and scikit-learn. The dataset was divided into 70% training, 15% validation and 15% testing subsets, with stratification used to preserve the minority failure class.

Three-fold stratified cross-validation was performed on the training data, followed by validation-based model comparison and classification-threshold selection.

The selected Random Forest model used a threshold of 0.35. On the holdout test set, it achieved 97.80% accuracy, 84.31% recall, 63.24% precision, an F2-score of 0.7904 and ROC-AUC of 0.9764.

The confusion matrix contained 43 true positives, 25 false positives, 1,424 true negatives and eight false negatives.

Automated tests were developed to check data validation, feature exclusion, classification metrics and prediction behaviour.

**[Insert the actual pytest results from `outputs/step9_all_tests_after.txt`.]**

**[If completed: Describe the deliberately introduced duplicate-UDI validation defect, observed failing test, restored code and successful regression test. Reference `DEBUGGING_LOG.md`.]**

The project also demonstrated inference using the saved model. Two valid command-line examples produced failure scores of 0.0012 and 0.0011, with neither triggering an alert. An invalid product-category input was used to demonstrate defensive input validation.

**Supporting evidence:** Source code, Git history where available, data audit, model metrics, confusion matrix, pytest output, debugging log and CLI prediction results.

## LO4 — K19, S15, B2, S7, B6: Ethics, Collaboration and Professional Practice

Ethical and professional considerations were incorporated into the solution design. The AI4I dataset is synthetic, and the prototype's reported performance should not be interpreted as evidence of real-world equipment reliability or financial savings.

Potential risks include false negatives, unnecessary maintenance alerts, changes in operating conditions, target leakage and inappropriate reliance on model outputs. These risks were addressed through explicit feature selection, failure-focused performance metrics, input validation and the proposal for human-reviewed advisory alerts.

The proposed deployment would initially operate in shadow mode. Engineers would review predictions, record outcomes and retain responsibility for maintenance decisions. Automatic shutdown of industrial equipment is outside the scope of the prototype.

Dataset attribution and licensing requirements have been considered. The dataset is published by the UCI Machine Learning Repository under the Creative Commons Attribution 4.0 International licence.

The project's proposed monitoring, review and rollback arrangements were informed by responsible AI risk-management principles, including those described in the NIST AI Risk Management Framework.

### Collaboration and Feedback

**Reviewer:** [Insert the real person's name or role]

**Date:** [Insert actual date]

**Artefact reviewed:** [Insert document, diagram, results table or CLI demonstration]

**Feedback received:** [Insert what the person actually said]

**Action taken:** [Explain what you changed, clarified or decided not to change, and why]

**Knowledge-sharing activity:** [Describe a real demonstration, discussion, code walkthrough or learning session and include its evidence]

**Supporting evidence:** Dataset citation, ethical risk register, proposed deployment and monitoring plan, dated feedback record and genuine knowledge-sharing evidence.

## Overall Evaluation

The project demonstrates an end-to-end machine learning prototype supported by documented technical decisions, performance evaluation, automated testing and responsible deployment considerations.

Random Forest provided stronger failure classification than the simpler baseline models, but the synthetic dataset, small number of failure examples and random evaluation split limit the strength of conclusions about future industrial performance.

The recommended next stage is independent operational validation using representative machine data, verified outcomes and feedback from maintenance engineers before considering a production pilot.
