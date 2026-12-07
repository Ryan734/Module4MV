# Debugging Log — Multiverse Module 4

## Experiment 001: Duplicate UDI Validation

**Experiment type:** Controlled fault injection

**Date:** 06/12/2026

**Requirement:** The application must reject training datasets containing duplicate UDI identifiers to preserve data integrity.

**Component tested:** `src/schema.py` — `validate_training_frame()`

**Automated test:** `test_duplicate_udi_rejected`

### 1. Initial condition

The original implementation validates the UDI column and raises a `ValueError` when duplicates are detected.

Initial test result: PASSED — test_duplicate_udi_rejected successfully confirmed that the application rejects duplicate UDI values before fault injection.

PASSED — test_duplicate_udi_rejected 

### 2. Deliberate defect introduced

The duplicate UDI validation check was temporarily commented out to simulate a missing data-integrity safeguard.

This was a deliberately introduced fault for testing purposes, not an accidental production defect.

### 3. Observed failure

Test result: FAILED — test_duplicate_udi_rejected

Error message: Failed: DID NOT RAISE <class 'ValueError'>

The test was expected to reject duplicate UDI identifiers by raising a ValueError. However, after the duplicate validation logic was deliberately disabled, the expected exception was not raised.

This confirmed that the automated test detected the deliberately introduced defect.

Evidence: outputs/step9_expected_failure.txt.

The test was expected to reject duplicate identifiers but did not receive the required exception.

### 4. Root cause

The validation logic responsible for identifying duplicate UDI values had been deliberately disabled. Consequently, the function could accept records with duplicate identifiers.

### 5. Corrective action

The original duplicate detection logic was restored from the backup of `src/schema.py`.

The restored implementation checks `frame["UDI"].duplicated().any()` and raises a `ValueError` when duplicate identifiers are found.

### 6. Retesting

Targeted test result: PASSED — test_duplicate_udi_rejected passed after restoring the duplicate UDI validation logic in src/schema.py.


Full regression test result: PASSED — All 15 automated tests passed following the correction, confirming that the deliberate defect was resolved without causing failures in the existing test suite.

Evidence:
- `outputs/step9_before.txt` — Initial passing test before fault injection.
- `outputs/step9_expected_failure.txt` — Test failure after deliberately disabling duplicate detection.
- `outputs/step9_fixed_retest.txt` — Passing test after restoring the correct code.
- `outputs/step9_all_tests_after.txt` — Full regression test results.

### 7. Impact and learning

This experiment demonstrated that automated tests can detect the removal of an important data-integrity safeguard.

Duplicate identifiers may indicate source-system errors, ingestion problems or repeated observations requiring investigation. Rejecting these records before model training prevents them from being silently accepted.

The experiment strengthened confidence in the software validation process. However, successful duplicate detection does not guarantee the absence of other data-quality issues or establish the predictive accuracy of the machine learning model.