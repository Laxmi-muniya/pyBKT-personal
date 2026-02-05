# Important Files to Learn pyBKT - Learning Path

## Priority Levels & Learning Order

### TIER 1: CORE UNDERSTANDING (Start Here)
**These files teach you the fundamental concepts of BKT model and data flow.**

#### 1. `source-py/pyBKT/models/Model.py` (Most Important)
**Location:** `source-py/pyBKT/models/Model.py` (600 lines)
**Priority:** ⭐⭐⭐⭐⭐ ESSENTIAL

**What it teaches:**
- High-level API design
- How user interacts with pyBKT
- Orchestration of entire workflow (fit → predict → evaluate)
- Parameter management (coef_, params())

**Key methods to understand:**
- Line 59-113: `fit()` and `partial_fit()` — entry point for training
- Line 114-156: `predict()` — entry point for inference
- Line 218-252: `evaluate()` — how metrics are computed
- Line 158-174: `coef_` property — accessing learned parameters
- Line 176-218: `params()` — formatting parameters

**Code snippet to study:**
```python
def partial_fit(self, data_path=None, data=None, **kwargs):
    """Shows data → model.fit_model pipeline"""
    all_data = self._data_helper(...)  # Preprocess
    for skill in all_data:
        self.fit_model[skill] = self._fit(...)  # Train each skill
```

**Why start here:** Understand the overall architecture before diving into math.

---

#### 2. `source-py/pyBKT/util/data_helper.py` (Critical for Data Understanding)
**Location:** `source-py/pyBKT/util/data_helper.py` (300+ lines)
**Priority:** ⭐⭐⭐⭐⭐ ESSENTIAL

**What it teaches:**
- How raw CSV/DataFrame → internal compact arrays
- Data validation and transformation
- Multi-resource handling (multilearn, multiprior, multipair, multigs)

**Key function to understand:**
- Line 1-300: `convert_data()` — the data transformation pipeline

**Code structure:**
```python
def convert_data(url, skill_name, defaults=None, model_type=None, ...):
    # 1. Read CSV or DataFrame
    # 2. Validate and filter by skill
    # 3. Convert responses (0,1 → 1,2)
    # 4. Create compact arrays:
    #    - data[subpart, timestep] = response
    #    - resources[timestep] = resource_id
    #    - starts, lengths = sequence boundaries
    # 5. Handle special models (multipair, multilearn, etc.)
    # 6. Return dict with all arrays
```

**Important concepts:**
```
Input DataFrame:
  user_id | skill    | correct | order_id
    1     | Algebra  |    1    |    1

Output data dict:
  data['data']      = [[2]]  (1 subpart, 1 response, value=2=correct)
  data['resources'] = [1]
  data['starts']    = [1]
  data['lengths']   = [1]
```

**Why important:** No machine learning without clean data. This is the bridge between user input and internal format.

---

### TIER 2: ALGORITHM CORE (Then Learn These)
**These files implement the actual EM algorithm and model mathematics.**

#### 3. `source-py/pyBKT/fit/EM_fit.py` (Heart of Training)
**Location:** `source-py/pyBKT/fit/EM_fit.py` (220+ lines)
**Priority:** ⭐⭐⭐⭐⭐ CRITICAL

**What it teaches:**
- E-step: forward and backward passes
- Soft count accumulation
- Parallelization strategy (multiprocessing)
- Log-likelihood computation

**Key functions:**
- Line 8-53: `EM_fit()` — main EM loop
- Line 56-150: `run()` — one E-step iteration
- Line 153-220: `inner()` — per-sequence computation (parallelized)

**The EM loop (high-level):**
```python
def EM_fit(model, data, tol=0.005, maxiter=100, parallel=True, fixed={}):
    for i in range(maxiter):
        # E-STEP
        result = run(data, model, ...)  # Compute softcounts
        
        # M-STEP
        model = M_step.run(model, result['all_trans_softcounts'], ...)
        
        # Check convergence
        if abs(loglik_change) <= tol:
            break
    
    return model, log_likelihoods
```

**Critical algorithm details:**
- Forward pass (lines 170-210): α recursion with normalization
- Backward pass (lines 213-245): γ and pair computation
- Softcount accumulation: how transitions/emissions are counted

**Why important:** This is where the math happens. Understanding E-step is key to everything.

---

#### 4. `source-py/pyBKT/fit/M_step.py` (Parameter Estimation)
**Location:** `source-py/pyBKT/fit/M_step.py` (80 lines)
**Priority:** ⭐⭐⭐⭐⭐ CRITICAL

**What it teaches:**
- How softcounts → parameters
- Maximum likelihood estimation
- Fixed parameter handling

**Single key function:**
```python
def run(model, trans_softcounts, emission_softcounts, init_softcounts, fixed={}):
    # Normalize softcounts to get probabilities:
    # learns = trans_softcounts[0,1] / sum(trans_softcounts[0,:])
    # guesses = emission_softcounts[state0, correct] / sum(...)
    # Returns: updated model dict
```

**Why important:** Closes the loop on EM. Shows how counts become parameters.

---

#### 5. `source-py/pyBKT/fit/predict_onestep.py` (Inference)
**Location:** `source-py/pyBKT/fit/predict_onestep.py` (140 lines)
**Priority:** ⭐⭐⭐⭐ VERY IMPORTANT

**What it teaches:**
- Using learned model for inference (E-step without M-step)
- One-step-ahead predictions
- State probability reconstruction
- Correctness probability computation

**Key functions:**
- Line 20-70: `run()` — main prediction entry
- Line 72-140: `predict_onestep_states()` — state reconstruction

**Algorithm outline:**
```python
def run(model, data):
    # 1. Run E-step (forward pass) only
    result = E_step_run(data, model, ...)  # Get forward messages α
    
    # 2. Compute next-state predictions
    state_predictions = predict_onestep_states(data, model, result['alpha_out'])
    
    # 3. Compute correctness predictions
    # P(correct) = guesses * P(unmastered) + (1-slips) * P(mastered)
    
    return (correct_predictions, state_predictions)
```

**Why important:** Prediction is the end goal. This shows how to use trained model.

---

### TIER 3: SUPPORTING INFRASTRUCTURE (Understand These)
**These files provide utilities and evaluation, but less critical than Tier 1-2.**

#### 6. `source-py/pyBKT/generate/random_model.py` (Parameter Initialization)
**Location:** `source-py/pyBKT/generate/random_model.py` (80 lines)
**Priority:** ⭐⭐⭐⭐ IMPORTANT

**What it teaches:**
- How to initialize random parameters
- Dirichlet distribution for priors
- Parameter structure

**Key function:**
```python
def random_model(num_resources=None, num_subparts=None, ...):
    # Uses Dirichlet priors to sample:
    # - As (transition matrices)
    # - emissions
    # - pi_0 (initial state)
    # Returns: model dict with all parameters
```

**Why important:** Understanding initialization helps with convergence and multiple EM runs.

---

#### 7. `source-py/pyBKT/util/metrics.py` (Evaluation Metrics)
**Location:** `source-py/pyBKT/util/metrics.py` (100 lines)
**Priority:** ⭐⭐⭐ IMPORTANT

**What it teaches:**
- How to evaluate predictions
- AUC, RMSE, accuracy implementations

**Key functions:**
```python
def auc(flat_true_values, pred_values):
    # Area under ROC curve
    
def rmse(flat_true_values, pred_values):
    # Root mean squared error
    
def accuracy(flat_true_values, pred_values):
    # Thresholded accuracy (pred > 0.5)
```

**Why important:** Need to validate model quality.

---

#### 8. `source-py/pyBKT/util/check_data.py` (Data Validation)
**Location:** `source-py/pyBKT/util/check_data.py` (3 lines!)
**Priority:** ⭐⭐⭐ IMPORTANT

**What it teaches:**
- Basic data integrity checks

**The function:**
```python
def check_data(data):
    if data["data"].shape[1] != data["resources"].shape[0]:
        raise IndexError("data and resource sizes must match")
```

**Why important:** Simple but catches bugs early.

---

#### 9. `source-py/pyBKT/models/Roster.py` (Online Student Tracking)
**Location:** `source-py/pyBKT/models/Roster.py` (600 lines)
**Priority:** ⭐⭐⭐ USEFUL FOR APPLICATIONS

**What it teaches:**
- How to track students in real-time
- State updates as new responses arrive
- Mastery state detection

**Key classes:**
```python
class Roster:
    def update_state(self, skill_name, student_name, correct):
        """Update single student's state with one response"""
    
    def get_mastery_prob(self, skill_name, student_name):
        """Get P(mastered) for student"""

class SkillRoster:
    # Per-skill state tracking
```

**Why important:** Bridge from model to real applications (adaptive systems).

---

### TIER 4: ADVANCED (Optional, Deep Dives)
**These files implement advanced features or specific variants.**

#### 10. `source-py/pyBKT/util/data_helper.py` (Multimodel Variants - lines 150-300)
**Location:** `source-py/pyBKT/util/data_helper.py` (lines 150-300)
**Priority:** ⭐⭐ OPTIONAL

**What it teaches:**
- multilearn: different learning rates per resource
- multiprior: different initial mastery by response type
- multipair: transitions depend on problem pairs
- multigs: different guess/slip per item

**Why important:** Advanced model variants for specific use cases.

---

#### 11. `source-py/pyBKT/util/crossvalidate.py` (Cross-Validation)
**Location:** `source-py/pyBKT/util/crossvalidate.py` (50+ lines)
**Priority:** ⭐⭐ OPTIONAL

**What it teaches:**
- K-fold cross-validation implementation
- Hyperparameter tuning

**Why important:** Rigorous model evaluation.

---

## Learning Path (Recommended Order)

### **Phase 1: Understand the Model (2-3 hours)**
1. Read: `Model.py` (whole file, focus on fit/predict/evaluate methods)
2. Read: `data_helper.py` (understand convert_data function)
3. **Exercise:** Trace a single student's response through the system

### **Phase 2: Understand Training (4-5 hours)**
4. Read: `EM_fit.py` (focus on E-step logic, lines 40-150)
5. Read: `M_step.py` (parameter updates)
6. **Exercise:** Work through forward pass step-by-step with a 3-response sequence

### **Phase 3: Understand Inference (1-2 hours)**
7. Read: `predict_onestep.py` (prediction logic)
8. **Exercise:** Predict on test data manually

### **Phase 4: Supporting Concepts (2-3 hours)**
9. Read: `random_model.py` (parameter initialization)
10. Read: `metrics.py` (evaluation)
11. Read: `check_data.py` (data validation)

### **Phase 5: Real Applications (2-3 hours)**
12. Read: `Roster.py` (online tracking)
13. **Exercise:** Build a simple online adaptive system

### **Phase 6: Advanced Features (Optional, 3+ hours)**
14. Study multimodel variants in `data_helper.py`
15. Study `crossvalidate.py`

---

## File Dependency Graph

```
User Input (CSV/DataFrame)
    ↓
    ├─ Model.py (orchestration)
    │   ├─ data_helper.py (preprocessing)
    │   │   └─ check_data.py (validation)
    │   │
    │   ├─ EM_fit.py (training - E-step)
    │   │   └─ M_step.py (training - M-step)
    │   │       ├─ generate/random_model.py (init)
    │   │       │   └─ dirrnd.py (Dirichlet sampling)
    │   │       │
    │   ├─ predict_onestep.py (inference)
    │   │
    │   └─ metrics.py (evaluation)
    │
    └─ Roster.py (online tracking)
```

---

## Quick Reference: What Each File Does

| File | Lines | Main Function | Learns You | Read Time |
|------|-------|---------------|-----------|-----------|
| **Model.py** | 600 | High-level API | Architecture, orchestration | 90 min |
| **data_helper.py** | 300 | Data preprocessing | CSV→arrays transformation | 60 min |
| **EM_fit.py** | 220 | E-step & EM loop | Forward/backward algorithm | 120 min |
| **M_step.py** | 80 | M-step updates | Parameter estimation | 30 min |
| **predict_onestep.py** | 140 | Inference | Prediction pipeline | 45 min |
| **random_model.py** | 80 | Parameter init | Dirichlet sampling | 30 min |
| **metrics.py** | 100 | Evaluation | AUC/RMSE/accuracy | 30 min |
| **check_data.py** | 3 | Data validation | Sanity checks | 5 min |
| **Roster.py** | 600 | Student tracking | Online updates | 90 min |
| **crossvalidate.py** | 50 | K-fold CV | Model validation | 30 min |

**Total reading time: 500-600 minutes (8-10 hours)**

---

## Study Guide: Understanding Checklist

### After reading Model.py, you should understand:
- [ ] How user calls `fit()`, `predict()`, `evaluate()`
- [ ] What happens in `partial_fit()` workflow
- [ ] How parameters are stored in `fit_model`
- [ ] How to access learned parameters via `coef_`

### After reading data_helper.py, you should understand:
- [ ] CSV format requirements (columns needed)
- [ ] How raw data becomes compact arrays
- [ ] What `data['data']`, `data['resources']`, `data['starts']`, `data['lengths']` mean
- [ ] Difference between multilearn, multiprior, multipair, multigs

### After reading EM_fit.py, you should understand:
- [ ] Forward pass (α) computation
- [ ] Backward pass (γ) computation
- [ ] How softcounts are accumulated
- [ ] Why normalization is needed (numerical stability)
- [ ] How log-likelihood is computed

### After reading M_step.py, you should understand:
- [ ] How trans_softcounts → learns & forgets
- [ ] How emission_softcounts → guesses & slips
- [ ] Why normalization is maximum likelihood
- [ ] How fixed parameters are handled

### After reading predict_onestep.py, you should understand:
- [ ] Why only E-step is needed for prediction (no learning)
- [ ] How α is used to compute next-state predictions
- [ ] How state predictions → correctness predictions
- [ ] Formula: P(correct) = g * P(unmastered) + (1-s) * P(mastered)

---

## Key Equations to Understand (by file)

### EM_fit.py
```
Forward: α_t(s) = normalize( Σ_s' α_{t-1}(s') * A(s'→s) * B(s, x_t) )
Softcount: pair(s'→s) ∝ α_t(s') * A(s'→s) * γ_{t+1}(s)
```

### M_step.py
```
learns_new = softcount[0→1] / (softcount[0→0] + softcount[0→1])
guesses_new = softcount[unmastered, correct] / softcount[unmastered, :]
```

### predict_onestep.py
```
state_pred_{t+1} = A.T @ α_t
P(correct) = guesses * state_pred[0] + (1-slips) * state_pred[1]
```

---

## Common Pitfalls & Where to Look

| Question | Read | Lines |
|----------|------|-------|
| "How does data flow in?" | data_helper.py | 1-100 |
| "What's the E-step?" | EM_fit.py | 50-150 |
| "What's the M-step?" | M_step.py | 1-80 |
| "How do predictions work?" | predict_onestep.py | 20-70 |
| "How are parameters stored?" | Model.py | 158-174 |
| "How do I initialize?" | random_model.py | 1-80 |
| "Why is it slow?" | EM_fit.py | 110-140 (parallelization) |
| "How do I add a feature?" | Model.py | Depends on feature |

