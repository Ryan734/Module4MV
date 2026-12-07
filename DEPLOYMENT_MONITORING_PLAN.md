
# Proposed Deployment and Monitoring Plan

## 1. Project

Machine Failure Risk Prediction Using Supervised Machine Learning

Status: Proposed deployment only. Not deployed to live machinery.

Selected model: Random Forest
Classification threshold: 0.35
Dataset: UCI AI4I 2020 Predictive Maintenance Dataset

## 2. Proposed Deployment Architecture

Sensor export / CMMS
        |
        v
Data adapter and input validation
        |
        v
Saved preprocessing and Random Forest pipeline
        |
        v
Advisory failure score and alert
        |
        v
Maintenance engineer review
        |
        v
Inspection, feedback and outcome record

The model provides advisory classification only.
It must not automatically stop equipment or trigger
safety-critical industrial controls.

## 3. Initial Deployment Approach

The system would initially operate in shadow mode.

Predictions would be recorded and reviewed without
automatically changing existing maintenance decisions.

Maintenance engineers would assess alerts and record
investigation outcomes.

Production use would require further validation using
real operational data.

## 4. Operational Monitoring

Monitor:
- Number of prediction requests.
- Prediction processing time.
- Invalid and incomplete inputs.
- Application exceptions.
- Model version and classification threshold.

## 5. Data Drift Monitoring

Compare incoming data against the training dataset.

Monitor:
- Air temperature in Kelvin.
- Process temperature in Kelvin.
- Rotational speed in RPM.
- Torque in Nm.
- Tool wear in minutes.
- Proportions of product Types L, M and H.

Investigate unexpected changes, invalid values
or observations outside expected operating ranges.

## 6. Prediction Drift Monitoring

Monitor:
- Distribution of model failure scores.
- Percentage of predictions triggering an alert.
- Changes in alert frequency over time.

Investigate sustained changes compared with a
documented baseline.

## 7. Model Performance Monitoring

Once confirmed failure outcomes are available, monitor:
- Precision.
- Recall.
- False positives.
- False negatives.
- Maintenance investigation outcomes.

Evaluate whether the model continues identifying
failures effectively without excessive false alerts.

## 8. Governance and Responsibilities

Maintenance engineer:
Reviews advisory alerts and records outcomes.

ML / software engineer:
Monitors model quality, data drift and technical errors.

IT / security team:
Manages access permissions, logging and system security.

Business owner:
Approves deployment, model updates and operational changes.

## 9. Rollback and Incident Response

If data integrity problems, unacceptable performance
or repeated application failures occur:

1. Suspend model-generated advisory alerts.
2. Continue existing manual maintenance procedures.
3. Investigate the cause and review monitoring records.
4. Restore the last approved model if appropriate.
5. Test and obtain approval before re-enabling alerts.

## 10. Retraining and Review

Retraining would be considered when:
- Input distributions change significantly.
- Verified failure-detection performance deteriorates.
- Machine operating conditions materially change.
- Sufficient new labelled observations are available.

Any updated model would require validation, approval,
version tracking and a rollback plan.

## 11. Current Limitations

This plan has not been implemented in production.

The AI4I dataset is synthetic and does not establish
real-world failure forecasting performance.

The model classifies observed operating conditions,
rather than predicting how many days remain until failure.


## 12. Offline Reference Results

The evaluated Random Forest prototype achieved:

- Classification threshold: 0.35
- Holdout recall: 84.31%
- Holdout precision: 63.24%
- False positives: 25
- False negatives: 8
- Test alert rate: approximately 4.53%

These values provide an offline reference for the
deployment proposal, not verified production baselines.

Operational monitoring thresholds would need to be
established using real manufacturing data.

