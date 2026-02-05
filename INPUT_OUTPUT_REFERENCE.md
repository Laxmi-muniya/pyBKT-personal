# pyBKT Input/Output Flow Map

## 1. INPUT ENTRY POINTS

### 1.1 Primary Input Entry: `Model.fit()` or `Model.partial_fit()`
**Location:** `source-py/pyBKT/models/Model.py` (lines 59-113)

```python
def fit(self, data_path=None, data=None, **kwargs):
    """Entry point for training"""
    self.partial_fit(data_path=data_path, data=data, **kwargs)

def partial_fit(self, data_path=None, data=None, **kwargs):
    """Main entry for data input - accepts either:
    - data_path: str (CSV file path)
    - data: pd.DataFrame (in-memory data)
    """
```

**Input formats:**
- **CSV file path:** `model.fit(data_path='students.csv', skills='Algebra')`
- **Pandas DataFrame:** `model.fit(data=df, skills='Algebra')`

**Required columns in data:**
```
user_id        : student identifier
skill_name     : skill/concept name
correct        : 0 (wrong) or 1 (correct)
order_id       : sequence order of responses
```

### 1.2 Data Preprocessing Layer
**Location:** `source-py/pyBKT/util/data_helper.py` (lines 1-300)

The `convert_data()` function:
- Reads CSV or DataFrame
- Filters by skill (regex matching)
- Converts to compact internal arrays
- Handles multilearn, multiprior, multipair, multigs variants

```python
def convert_data(url, skill_name, defaults=None, model_type=None, ...):
    """Converts CSV/DataFrame → internal compact representation"""
    # Returns: data dict with keys:
    #   'data', 'resources', 'starts', 'lengths', 'resource_names', 'gs_names', 'index'
```

---

## 2. INTERNAL DATA FLOW

### 2.1 Raw Data Format (What User Provides)
```
CSV file or pandas DataFrame:
┌─────────┬────────────┬─────────┬──────────┐
│ user_id │ skill_name │ correct │ order_id │
├─────────┼────────────┼─────────┼──────────┤
│    1    │ Fraction   │    1    │    1     │  ✓ correct
│    1    │ Fraction   │    0    │    2     │  ✗ incorrect
│    2    │ Fraction   │    1    │    1     │  ✓ correct
└─────────┴────────────┴─────────┴──────────┘
```

### 2.2 Internal Compact Format (After data_helper.convert_data())
```python
data = {
    'data':           # ndarray, shape (num_subparts, total_timesteps)
                      # Values: 0=no response, 1=incorrect, 2=correct
    
    'resources':      # ndarray, shape (total_timesteps,)
                      # Resource/template ID for each response
    
    'starts':         # ndarray, shape (num_sequences,)
                      # Starting index of each student's sequence
    
    'lengths':        # ndarray, shape (num_sequences,)
                      # Length of each student's sequence
    
    'resource_names': # dict: maps name → resource_id
    'gs_names':       # dict: maps name → subpart_id
    'index':          # original dataframe indices
    'multiprior_index': # indices of phantom rows (if multiprior)
}
```

### 2.3 Example Transformation
```
Input CSV:
    user_id | skill    | correct | order_id
         1  | Algebra  |    1    |    1
         1  | Algebra  |    0    |    2
         2  | Algebra  |    1    |    1

Internal format after convert_data():
    data['data']      = [[2, 1, 2]]              # 1 subpart, 3 timesteps
    data['resources'] = [1, 1, 1]               # all resource 1
    data['starts']    = [1, 3]                  # student 1 at idx 1, student 2 at idx 3
    data['lengths']   = [2, 1]                  # student 1: 2 responses, student 2: 1
```

---

## 3. TRAINING & COMPUTATION FLOW

### 3.1 E-Step (Inference)
**Location:** `source-py/pyBKT/fit/EM_fit.py`

```
Input:  data (compact format), model (parameters)
        ↓
    Forward Pass (E-step)
        For each student sequence:
          - Compute α (forward messages) = P(state | history)
          - Accumulate log-likelihood
        ↓
    Backward Pass (Softcounts)
        For each sequence:
          - Compute γ (backward messages)
          - Accumulate transition & emission softcounts
        ↓
Output: softcounts (expected transition/emission counts)
        log-likelihood (convergence metric)
        alpha_out (forward messages for prediction)
```

### 3.2 M-Step (Optimization)
**Location:** `source-py/pyBKT/fit/M_step.py`

```
Input:  softcounts (from E-step)
        ↓
    Normalize softcounts
        ↓
    Compute MLE parameters:
        learns = softcount[0→1] / (softcount[0→0] + softcount[0→1])
        forgets = softcount[1→0] / (softcount[1→0] + softcount[1→1])
        guesses = softcount[unmastered, correct] / total_unmastered
        slips = softcount[mastered, incorrect] / total_mastered
        ↓
Output: Updated model parameters
```

### 3.3 EM Loop
**Location:** `source-py/pyBKT/fit/EM_fit.py::EM_fit()` (lines 8-53)

```
REPEAT (up to maxiter times):
    1. E-step: run() → softcounts, log_likelihood
    2. M-step: M_step.run() → updated model
    3. Check convergence: |log_likelihood_change| < tol
    
RETURN: final model, log_likelihood_trace
```

---

## 4. OUTPUT LOCATIONS

### 4.1 Primary Output: `Model.predict()`
**Location:** `source-py/pyBKT/models/Model.py` (lines 114-156)

```python
def predict(self, data_path=None, data=None) -> pd.DataFrame:
    """
    INPUT: test data (same format as training)
    OUTPUT: DataFrame with predictions
    """
```

**Output DataFrame columns:**
```
user_id              : student ID
skill_name           : skill name
correct              : actual response (0 or 1)
correct_predictions  : P(correct) predicted by model
state_predictions    : P(mastered | history)
order_id             : sequence order
```

**Example output:**
```
   user_id   skill_name  correct  correct_predictions  state_predictions
0    101     Fraction      1           0.6920            0.2828
1    101     Fraction      0           0.5499            0.5178
2    102     Fraction      1           0.8041            0.1006
```

### 4.2 Learned Parameters Output: `Model.coef_`
**Location:** `source-py/pyBKT/models/Model.py` (lines 158-174)

```python
@property
def coef_(self) -> dict:
    """
    OUTPUT: Learned parameters per skill
    Returns: {skill_name: {param_name: value}}
    """
    # Example output:
    # {
    #   'Fraction': {
    #       'prior': 0.453,
    #       'learns': array([0.234, 0.198]),
    #       'forgets': array([0.012, 0.008]),
    #       'guesses': array([0.25, 0.30]),
    #       'slips': array([0.05, 0.08])
    #   }
    # }
```

### 4.3 Human-Readable Parameters: `Model.params()`
**Location:** `source-py/pyBKT/models/Model.py` (lines 176-218)

```python
def params(self) -> pd.DataFrame:
    """
    OUTPUT: Parameters as formatted DataFrame
    """
    # Example output:
    #                           value
    # skill     param   class          
    # Fraction  prior   default 0.45300
    #           learns  res_1   0.23400
    #                   res_2   0.19800
    #           guesses default 0.25000
    #           slips   default 0.05000
```

### 4.4 Evaluation Output: `Model.evaluate()`
**Location:** `source-py/pyBKT/models/Model.py` (lines 218-252)

```python
def evaluate(self, data=None, data_path=None, metric=metrics.rmse) -> float:
    """
    INPUT: test data, metric function
    OUTPUT: Single scalar metric value
    """
    # Example outputs:
    # model.evaluate(data_path='test.csv', metric='auc')    → 0.7234
    # model.evaluate(data_path='test.csv', metric='rmse')   → 0.3145
    # model.evaluate(data_path='test.csv', metric='accuracy') → 0.8892
```

### 4.5 Cross-Validation Output: `Model.crossvalidate()`
**Location:** `source-py/pyBKT/models/Model.py` (lines 254-320)

```python
def crossvalidate(self, data=None, data_path=None, metric=metrics.rmse, **kwargs) -> pd.DataFrame:
    """
    INPUT: training data, metric, folds, seed
    OUTPUT: DataFrame with CV results per skill
    """
    # Example output (for k=5 folds):
    #                              mean_error
    # skill
    # Fraction                       0.38005
    # Percentage                     0.42757
    # Algebra                        0.45754
    # ...
```

### 4.6 Model Serialization Output: `Model.save()`
**Location:** `source-py/pyBKT/models/Model.py` (lines 316-324)

```python
def save(self, loc: str):
    """
    INPUT: file path (e.g., 'model.pkl')
    OUTPUT: Pickled model file on disk
    """
    model.save('my_model.pkl')  # Saves to file
```

---

## 5. COMPLETE INPUT → OUTPUT PIPELINE

```
┌────────────────────────────────────────────────────────────┐
│                   TRAINING PHASE                           │
├────────────────────────────────────────────────────────────┤
│                                                            │
│  INPUT (User provides):                                   │
│    model.fit(data_path='train.csv' or data=df, ...)      │
│                          ↓                                 │
│                  data_helper.convert_data()               │
│                  (CSV → internal arrays)                   │
│                          ↓                                 │
│              EM_fit.EM_fit() [multiple iterations]        │
│                E-step: compute softcounts                 │
│                M-step: update parameters                  │
│                          ↓                                 │
│  OUTPUT (Model stores):                                   │
│    model.fit_model[skill] = {                            │
│      'learns': [...],                                    │
│      'forgets': [...],                                   │
│      'guesses': [...],                                   │
│      'slips': [...],                                     │
│      'prior': 0.xxx                                      │
│    }                                                      │
│                                                            │
└────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────┐
│                   INFERENCE PHASE                          │
├────────────────────────────────────────────────────────────┤
│                                                            │
│  INPUT (User provides):                                   │
│    predictions = model.predict(data_path='test.csv')     │
│                          ↓                                 │
│                  data_helper.convert_data()               │
│                  (CSV → internal arrays)                   │
│                          ↓                                 │
│          predict_onestep.run() [E-step only]             │
│                (no M-step, just inference)                │
│                          ↓                                 │
│  OUTPUT (User receives):                                  │
│    DataFrame with columns:                               │
│      - user_id                                           │
│      - skill_name                                        │
│      - correct (actual)                                  │
│      - correct_predictions (model's P(correct))          │
│      - state_predictions (model's P(mastered))           │
│                                                            │
│  Alternative outputs:                                     │
│    - model.coef_              → learned parameters        │
│    - model.params()           → formatted parameters      │
│    - model.evaluate(data)     → single metric (float)     │
│    - model.crossvalidate()    → DataFrame with CV scores  │
│                                                            │
└────────────────────────────────────────────────────────────┘
```

---

## 6. QUICK REFERENCE: INPUT/OUTPUT LOCATIONS

| Operation | Input Location | Entry Point | Processing | Output Location |
|-----------|----------------|-------------|-----------|-----------------|
| **Fit** | CSV / DataFrame | `Model.fit()` | `EM_fit.EM_fit()` | `Model.fit_model[skill]` |
| **Predict** | CSV / DataFrame | `Model.predict()` | `predict_onestep.run()` | **DataFrame** with predictions |
| **Evaluate** | CSV / DataFrame | `Model.evaluate()` | `metrics.py` functions | **float** (metric value) |
| **Get params** | (none) | `Model.coef_` | (none) | **dict** {skill → parameters} |
| **Format params** | (none) | `Model.params()` | (none) | **DataFrame** (formatted) |
| **Cross-validate** | CSV / DataFrame | `Model.crossvalidate()` | `crossvalidate.py` | **DataFrame** (CV results) |
| **Save model** | (internal) | `Model.save()` | `pickle.dump()` | **File** (.pkl) |
| **Load model** | File (.pkl) | `Model.load()` | `pickle.load()` | `Model.fit_model[skill]` |

---

## 7. DATA FLOW DIAGRAM (TEXT)

```
┌─────────────────────────┐
│   CSV or DataFrame      │
│   (raw student data)    │
└────────────┬────────────┘
             │
             ↓
     ┌───────────────────┐
     │  data_helper.py   │
     │  convert_data()   │  ← Lines 1-300
     └────────┬──────────┘
              │
              ↓
    ┌─────────────────────────┐
    │ Compact Internal Format │
    │ (arrays, dicts)         │
    └────────┬────────────────┘
             │
        ┌────┴─────┐
        │           │
        ↓ TRAIN     ↓ TEST
        │           │
    ┌───┴────┐  ┌──┴──────────┐
    │EM_fit  │  │predict_one  │
    │(E+M)   │  │step.run()   │
    │lines   │  │(E only)     │
    │40-150  │  │lines 1-50   │
    └───┬────┘  └──┬──────────┘
        │          │
        ↓          ↓
   ┌─────────┐ ┌──────────┐
   │Learned  │ │Forward   │
   │Params   │ │Messages  │
   │(learns, │ │(α)       │
   │forgets..│ │          │
   └────┬────┘ └──┬───────┘
        │         │
        ├─────────┤
        │
        ↓
   ┌─────────────────┐
   │ Model.predict() │
   │ (lines 114-156) │
   └────────┬────────┘
            │
            ↓
     ┌──────────────────┐
     │ OUTPUT DataFrame │
     │ - user_id        │
     │ - skill_name     │
     │ - correct        │
     │ - predictions    │  ← USER GETS THIS
     │ - state_preds    │
     └──────────────────┘
```

---

## 8. KEY FILES SUMMARY

| File | Lines | Purpose | Input | Output |
|------|-------|---------|-------|--------|
| `Model.py` | 1-600 | High-level API | CSV/DataFrame | DataFrame / dict / float |
| `EM_fit.py` | 40-150 | E-step + EM loop | model, data | softcounts, model |
| `M_step.py` | 1-80 | Parameter updates | softcounts | updated model |
| `predict_onestep.py` | 1-140 | Inference only | model, data | correctness & state predictions |
| `data_helper.py` | 1-300 | Data preprocessing | CSV/DataFrame | compact arrays |
| `check_data.py` | 1-3 | Validation | data dict | (none, raises if invalid) |
| `metrics.py` | 1-100 | Evaluation | predictions, truth | float (metric) |
| `Roster.py` | 1-600 | Online student tracking | (state updates) | state beliefs |

