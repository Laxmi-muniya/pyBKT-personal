# Model.py Line-by-Line Explanation

## File: `source-py/pyBKT/models/Model.py`

This is the **main entry point** for all pyBKT operations. Every user interaction goes through this class.

---

## LINES 1-23: FILE HEADER AND IMPORTS

```python
#########################################
# Model.py                              #  (Lines 1-3: Header comment)
# Model                                 #
#                                       #
# @author Anirudhan Badrinath           #
# Last edited: 07 April 2021            #
#########################################
```
**Explanation:** Standard Python file header with metadata.

```python
import numpy as np                       # (Line 9)
```
**What it does:** NumPy for numerical operations (arrays, matrices)
**Used for:** Parameter storage, matrix operations in EM algorithm

```python
import numbers                           # (Line 10)
```
**What it does:** Python standard library for type checking
**Used for:** Validating parameter types (is it a number? is it an array?)

```python
import os                                # (Line 11)
```
**What it does:** Operating system operations
**Used for:** File path validation, checking if CSV exists

```python
import pandas as pd                      # (Line 12)
```
**What it does:** Data manipulation library
**Used for:** Reading CSV files, DataFrame operations, pretty printing

```python
import random                            # (Line 13)
```
**What it does:** Random number generation
**Used for:** Random seed initialization

```python
import pickle                            # (Line 14)
```
**What it does:** Python serialization module
**Used for:** Saving/loading trained models to/from disk

```python
import urllib.request as urllib2         # (Line 15)
```
**What it does:** HTTP requests (legacy Python 2 naming)
**Used for:** Fetching datasets from URLs

```python
from pyBKT.generate import synthetic_data, random_model_uni        # (Lines 16-18)
from pyBKT.fit import EM_fit, predict_onestep
from pyBKT.util import crossvalidate, data_helper, check_data, metrics
```
**Explanation:** Importing internal modules:
- `generate`: Creates synthetic data, random models
- `fit`: EM algorithm (EM_fit), prediction (predict_onestep)
- `util`: Data preprocessing, evaluation, validation

**These are the core computation modules that Model.py orchestrates.**

```python
pd.options.display.float_format = '{:,.5f}'.format  # (Line 19)
```
**What it does:** Configure pandas to display floats with 5 decimal places
**Used for:** Pretty-printing parameters

---

## LINES 21-44: CLASS DEFINITION AND CLASS VARIABLES

```python
class Model:                             # (Line 21)
```
**What it does:** Defines the Model class
**Purpose:** All BKT operations (fit, predict, evaluate) go through this class

### Class Constants (Lines 22-46)

```python
    MODELS_BKT = ['multilearn', 'multiprior', 'multipair', 'multigs']  # (Line 22)
```
**What it does:** Lists 4 model variants for advanced resource handling
- `multilearn`: Different learning rates per resource
- `multiprior`: Different initial mastery by response type
- `multipair`: Transitions depend on problem pairs
- `multigs`: Different guess/slip per item

**Used in:** Model validation, determining model type

```python
    MODEL_ARGS = ['parallel', 'num_fits', 'seed', 'defaults'] + MODELS_BKT  # (Line 23)
```
**What it does:** Valid arguments for `__init__()`
**Order matters:** These are allowed keyword arguments when creating a Model

```python
    FIT_ARGS = ['skills', 'num_fits', 'defaults', 'fixed',
                'parallel', 'forgets', 'preload'] + MODELS_BKT  # (Lines 24-26)
```
**What it does:** Valid arguments for `fit()` and `partial_fit()`
- `skills`: Which skills to fit (regex pattern)
- `num_fits`: Number of EM initialization runs
- `defaults`: Column name mappings
- `fixed`: Parameters to keep constant
- `parallel`: Use multiprocessing?
- `forgets`: Include forgetting parameter?
- `preload`: Skip EM, just use initialized parameters?

```python
    CV_ARGS = FIT_ARGS + ['folds', 'seed']  # (Line 27)
```
**What it does:** Valid arguments for `crossvalidate()`
**Addition:** `folds` (k-fold CV) and `seed` (reproducibility)

```python
    DEFAULTS = {
        'num_fits': 5,                   # (Line 28)
        'defaults': None,
        'parallel': True,
        'skills': '.*',
        'seed': lambda: random.randint(0, int(1e8)),
        'folds': 5,
        'forgets': False,
        'fixed': None,
        'model_type': [False] * len(MODELS_BKT)
    }
```
**What it does:** Default values for all hyperparameters
- `num_fits: 5` — Run EM 5 times, keep best
- `parallel: True` — Use all CPU cores
- `skills: '.*'` — Fit all skills (regex matches everything)
- `forgets: False` — Don't include forgetting by default
- `model_type: [False, False, False, False]` — No advanced models by default

```python
    DEFAULTS_BKT = {
        'order_id': 'order_id',          # (Lines 34-43)
        'skill_name': 'skill_name',
        'correct': 'correct',
        'user_id': 'user_id',
        'multilearn': 'template_id',
        'multiprior': 'correct',
        'multipair': 'problem_id',
        'multigs': 'template_id',
        'folds': 'template_id'
    }
```
**What it does:** Default CSV column names for AssistMents dataset
**Purpose:** Auto-detect columns if they match these names

```python
    INITIALIZABLE_PARAMS = ['prior', 'learns', 'guesses', 'slips', 'forgets']  # (Line 44)
```
**What it does:** Lists all learnable parameters
**Used in:** `coef_` property to extract parameters

---

## LINES 46-56: `__init__()` METHOD

```python
    def __init__(self, **kwargs):        # (Line 46)
```
**What it does:** Constructor, called when user creates Model: `model = Model(...)`
**`**kwargs`:** Accepts arbitrary keyword arguments (seed, num_fits, etc.)

```python
        """
        Constructs a BKT Model. Takes arguments parallel, num_fits, seed, defaults,
        and any model variant(s) that may be used. Note that all of these can be modified
        during fit/crossvalidation time.

        >>> model = Model(seed = 42)
        >>> model
        Model(parallel=True, num_fits=5, seed=42, defaults=None)
        """
```
**Docstring:** Shows usage examples and what arguments are accepted

```python
        self.fit_model = None             # (Line 58)
```
**What it does:** Initialize empty model dict
**Purpose:** Will store trained models for each skill after fitting
**Value:** `None` initially (not trained yet)

```python
        self.manual_param_init = False    # (Line 59)
```
**What it does:** Flag indicating if user manually set parameters
**Purpose:** Prevents certain checks if user provided initial parameters

```python
        self._check_args(Model.MODEL_ARGS, kwargs)  # (Line 60)
```
**What it does:** Validates that all kwargs are in allowed list
**Purpose:** Catch typos early (e.g., `Model(num_fit=5)` → error!)

```python
        self.keep = {}                    # (Line 61)
```
**What it does:** Tracks which parameters should persist across fits
**Purpose:** Some settings stick around, others reset

```python
        self._update_param(['parallel', 'num_fits', 'seed', 'defaults'], kwargs, keep=True)  # (Line 62)
```
**What it does:** 
1. Extract these parameters from kwargs
2. Set as instance attributes (self.parallel, self.num_fits, etc.)
3. Mark them as persistent (keep=True)

**After this line:** `self.parallel`, `self.num_fits`, `self.seed`, `self.defaults` are set

```python
        self._update_param('model_type', self._update_defaults(kwargs), keep=True)  # (Line 63)
```
**What it does:**
1. Call `_update_defaults()` to check for model variants in kwargs
2. Set model_type (which advanced models to use)
3. Mark as persistent

**Result:** `self.model_type = [False, False, False, False]` (or some True values if specified)

---

## LINES 59-113: `fit()` METHOD

```python
    def fit(self, data_path = None, data = None, **kwargs):  # (Line 65)
```
**What it does:** Entry point for training
**Arguments:**
- `data_path`: Path to CSV file
- `data`: Pandas DataFrame
- `**kwargs`: Training options (skills, forgets, etc.)

```python
        """
        Fits a BKT model given model and data information. Takes arguments skills,
        number of initialization fits, default column names (i.e. correct, skill_name),
        parallelization, and model types. Resets model state if uninitialized.

        >>> model = Model(seed = 42)
        >>> model.fit(data_path = 'as.csv', forgets = True, skills = 'Box and Whisker')
        >>> model.evaluate(data_path = 'as.csv', metric = 'auc')
        0.6128265543747811
        """
```
**Docstring:** Shows complete example workflow

```python
        if not self.manual_param_init:    # (Line 80)
            self.fit_model = {}
```
**What it does:** Initialize empty dict for fitted models
**Condition:** Only do this if user didn't manually set parameters
**Result:** `self.fit_model = {}` before training

```python
        self.partial_fit(data_path = data_path, data = data, **kwargs)  # (Line 81)
```
**What it does:** Delegate to `partial_fit()` (actual implementation)
**Why separate?** Allows fitting incrementally (fit multiple times)

---

## LINES 83-127: `partial_fit()` METHOD (MAIN TRAINING LOGIC)

```python
    def partial_fit(self, data_path = None, data = None, **kwargs):  # (Line 83)
```
**What it does:** Actual training logic
**Purpose:** Can be called multiple times to incrementally train

```python
        """
        Partially fits a BKT model given model and data information...
        Behaviour is to ignore if the model is changed between partial fits
        since parameters are copied but data is reprocessed.
        """
```

```python
        self._check_data(data_path, data)  # (Line 105)
```
**What it does:** Validate that either data_path OR data is provided (not both, not neither)
**Purpose:** Catch user errors

```python
        self._check_args(Model.FIT_ARGS, kwargs)  # (Line 106)
```
**What it does:** Validate all kwargs are in allowed list
**Purpose:** Catch typos in parameter names

```python
        self._update_param(['skills', 'num_fits', 'defaults', 'fixed',
                            'parallel', 'forgets'], kwargs)  # (Lines 107-108)
```
**What it does:** Extract these from kwargs and set as instance attributes
**Result:** `self.skills`, `self.num_fits`, etc. are now set

```python
        if self.fit_model is None or self.fit_model == {}:  # (Line 109)
            self.fit_model = {}
```
**What it does:** Make sure fit_model dict exists
**Purpose:** Initialize if first training

```python
        if self.fit_model == {} or (self.manual_param_init and self.fit_model):  # (Lines 110-111)
            self._update_param('model_type', self._update_defaults(kwargs))
```
**What it does:** Update model type if needed
**Purpose:** Handle advanced model variants

```python
        self.manual_param_init = True     # (Line 112)
```
**What it does:** Mark that model is now being trained
**Purpose:** Prevent certain auto-resets

```python
        all_data = self._data_helper(data_path, data, self.defaults, self.skills, self.model_type)  # (Line 113)
```
**What it does:** 
1. Call data_helper to convert CSV/DataFrame → compact arrays
2. Filter by skills (regex matching)
3. Handle multimodel variants
**Returns:** `all_data` dict with keys: {skill_name: {data, resources, starts, lengths, ...}}

```python
        self._update_param(['skills'], {'skills': list(all_data.keys())})  # (Line 114)
```
**What it does:** Update self.skills with actual skills found in data
**Purpose:** Normalize skill list

```python
        for skill in all_data:            # (Line 115)
            self.fit_model[skill] = self._fit(all_data[skill], skill, self.forgets, 
                                              preload = kwargs['preload'] if 'preload' in kwargs else False)
```
**What it does:** For each skill, train a separate BKT model
1. Call `_fit()` which runs EM algorithm
2. Store result in `self.fit_model[skill]`

**Result:** Each skill has its own learned parameters

```python
        self.manual_param_init = False    # (Line 117)
```
**What it does:** Reset flag after training

---

## LINES 128-156: `predict()` METHOD

```python
    def predict(self, data_path = None, data = None):  # (Line 128)
```
**What it does:** Generate predictions on new data
**Arguments:** Same format as fit (CSV or DataFrame)
**Returns:** DataFrame with predictions

```python
        self._check_data(data_path, data)  # (Line 147)
```
**What it does:** Validate data input

```python
        if self.fit_model is None:        # (Line 148)
            raise ValueError("model has not been fitted yet")
```
**What it does:** Check that user trained model first
**Purpose:** Can't predict without trained model

```python
        all_data, df = self._data_helper(data_path = data_path, data = data,
                             defaults = self.defaults, skills = self.skills,
                             model_type = self.model_type, gs_ref = self.fit_model,
                             resource_ref = self.fit_model,
                             return_df = True)  # (Lines 149-154)
```
**What it does:**
1. Convert test data to internal format
2. Also return original DataFrame (return_df=True)
3. Use gs_ref and resource_ref from fitted model

```python
        # default best effort prediction of 0.5
        df['correct_predictions'] = 0.5   # (Line 155-156)
        df['state_predictions'] = 0.5
```
**What it does:** Initialize prediction columns with default value (0.5 = uncertain)
**Purpose:** In case some data can't be predicted

```python
        for skill in all_data:            # (Line 157)
            correct_predictions, state_predictions = self._predict(self.fit_model[skill], all_data[skill])
```
**What it does:** For each skill, call `predict_onestep.run()` to get predictions

```python
            state_predictions = state_predictions[1]  # (Line 158)
```
**What it does:** Extract P(mastered) = state_predictions[1]
**Note:** state_predictions is shape (2, T) with [P(unmastered), P(mastered)]

```python
            if all_data[skill]['multiprior_index'] is not None:  # (Lines 159-160)
                correct_predictions = np.delete(correct_predictions, all_data[skill]['multiprior_index'])
                state_predictions = np.delete(state_predictions, all_data[skill]['multiprior_index'])
```
**What it does:** Remove phantom predictions for multiprior model
**Why?** Multiprior adds fake rows during preprocessing

```python
            df.loc[all_data[skill]['index'], 'correct_predictions'] = correct_predictions  # (Lines 161-162)
            df.loc[all_data[skill]['index'], 'state_predictions'] = state_predictions
```
**What it does:** Put predictions back into original DataFrame at correct indices

```python
        return df  # (Line 163)
```
**Returns:** Full DataFrame with added columns:
- `correct_predictions`: P(correct on this attempt)
- `state_predictions`: P(mastered | history)

---

## LINES 218-252: `evaluate()` METHOD

```python
    def evaluate(self, data = None, data_path = None, metric = metrics.rmse):  # (Line 218)
```
**What it does:** Evaluate model on data using a metric
**Arguments:**
- `data`: DataFrame or path
- `metric`: Function to compute (rmse, auc, accuracy, etc.)

```python
        self._check_data(data_path, data)  # (Line 232)
        if not isinstance(metric, (tuple, list)):  # (Line 233)
            metric = [metric]
```
**What it does:** Allow single metric or list of metrics

```python
        if self.fit_model is None:        # (Line 234)
            raise ValueError("model has not been fitted yet")
```
**What it does:** Require model to be trained first

```python
        all_data = self._data_helper(data_path, data, self.defaults, self.skills, self.model_type,
                                     gs_ref = self.fit_model, resource_ref = self.fit_model)  # (Lines 248-249)
```
**What it does:** Preprocess evaluation data

```python
        results = self._evaluate(all_data, metric)  # (Line 250)
        return results[0] if len(results) == 1 else results  # (Line 251)
```
**What it does:** Compute metric(s) and return (single value or list)

---

## LINES 158-174: `coef_` PROPERTY (GET)

```python
    @property  # (Line 158)
    def coef_(self):
```
**What it does:** Allow accessing learned parameters like `model.coef_`
**Note:** `@property` decorator makes this look like an attribute, not a method call

```python
        """
        Returns the learned or preset parameters in the BKT model. Errors if model
        has not been fit or initialized. Note that the parameters are unique for
        each trained skill.
        """
```

```python
        if not self.fit_model:            # (Line 164)
            raise ValueError("model has not been trained or initialized")
```
**What it does:** Check model is trained

```python
        return {skill: {param: self.fit_model[skill][param] for param in Model.INITIALIZABLE_PARAMS
                        if param in self.fit_model[skill]}
                for skill in self.fit_model}  # (Lines 165-167)
```
**What it does:** 
1. Loop over all skills
2. For each skill, extract parameters (prior, learns, guesses, slips, forgets)
3. Return nested dict

**Example output:**
```python
{
  'Fraction': {
    'learns': array([0.17969027]),
    'forgets': array([0.01269486]),
    'guesses': array([0.26595481]),
    'slips': array([0.14831746]),
    'prior': 0.8268892896231745
  }
}
```

---

## LINES 176-215: `coef_` PROPERTY (SET)

```python
    @coef_.setter  # (Line 176)
    def coef_(self, values, fixed = None):
```
**What it does:** Allow setting parameters manually: `model.coef_ = {...}`
**Purpose:** Initialize with known parameters before training

```python
        self.fit_model = {}               # (Line 181)
        for skill in values:              # (Line 182)
            if skill not in self.fit_model:
                self.fit_model[skill] = {}
```
**What it does:** Create skill entry in fit_model

```python
            if not self._check_params(values[skill]):  # (Line 185)
                raise ValueError("error in length, type or non-existent parameter")
```
**What it does:** Validate parameter format

```python
            for param in values[skill]:   # (Lines 186-187)
                self.fit_model[skill][param] = values[skill][param]
```
**What it does:** Store parameters

```python
        self.manual_param_init = True     # (Line 188)
```
**What it does:** Mark that user manually initialized parameters

---

## LINES 216-259: `params()` METHOD

```python
    def params(self):  # (Line 216)
```
**What it does:** Return learned parameters in human-readable DataFrame format

```python
        coefs = self.coef_  # (Line 232)
        formatted_coefs = []
```

**What it does:** Get parameters dict, then format each

```python
        for skill in coefs:               # (Lines 233-237)
            for param in coefs[skill]:
                classes = self._format_param(skill, param, coefs[skill][param])
                for class_ in classes:
                   formatted_coefs.append((skill, param, str(class_), classes[class_]))
```
**What it does:** 
1. Loop over each skill
2. Loop over each parameter
3. Format with resource/subpart indices
4. Append to list

```python
        df = pd.DataFrame(formatted_coefs)  # (Lines 238-241)
        df.columns = ['skill', 'param', 'class', 'value']
        return df.set_index(['skill', 'param', 'class'])
```
**What it does:** Convert list to DataFrame with multi-index

**Example output:**
```
                          value
skill     param   class          
Fraction  prior   default 0.67443
          learns  res_1   0.16737
                  res_2   0.33788
          guesses default 0.31793
```

---

## LINES 261-269: `save()` METHOD

```python
    def save(self, loc):  # (Line 261)
```
**What it does:** Save trained model to disk

```python
        with open(loc, 'wb') as handle:  # (Line 264)
            pickle.dump(self, handle, protocol=pickle.HIGHEST_PROTOCOL)
```
**What it does:** 
1. Open file in binary write mode
2. Serialize entire Model object to file
3. Use highest protocol for best compatibility

---

## LINES 271-277: `load()` METHOD

```python
    def load(self, loc):  # (Line 271)
```
**What it does:** Load trained model from disk

```python
        with open(loc, 'rb') as handle:  # (Line 274)
            orig_model = pickle.load(handle)
```
**What it does:** Deserialize Model from file

```python
        for attr in vars(orig_model):    # (Lines 275-276)
            setattr(self, attr, getattr(orig_model, attr))
```
**What it does:** Copy all attributes from loaded model to self

---

## LINES 279-284: `fetch_dataset()` METHOD

```python
    def fetch_dataset(self, link, loc):  # (Line 279)
```
**What it does:** Download dataset from URL

```python
        file_data = urllib2.urlopen(link)  # (Line 282)
        name = link.split('/')[-1]
        with open(os.path.normpath(loc + '/' + name), 'wb') as f:  # (Line 284)
            f.write(file_data.read())
```
**What it does:** Download and save to local file

---

## LINES 287-305: `_data_helper()` METHOD (INTERNAL)

```python
    def _data_helper(self, data_path, data, defaults, skills, model_type, 
                     gs_ref = None, resource_ref = None, return_df = False, folds = False):  # (Lines 287-290)
        """ Processes data given defaults, skills, and the model type. """
```
**What it does:** Wrapper around data_helper.convert_data()
**Purpose:** Standardize data preprocessing

```python
        if isinstance(data_path, str):    # (Line 292)
            data_p = data_helper.convert_data(...)
        elif isinstance(data, pd.DataFrame):
            data_p = data_helper.convert_data(...)
```
**What it does:** Call convert_data with either file path or DataFrame

```python
        if not return_df:                 # (Line 300)
            for d in data_p.values():
                check_data.check_data(d)
        else:
            for d in data_p[0].values():
                check_data.check_data(d)
```
**What it does:** Validate each skill's data

```python
        return data_p  # (Line 304)
```
**Returns:** Dict of preprocessed data per skill

---

## LINES 306-340: `_fit()` METHOD (TRAINS ONE SKILL)

```python
    def _fit(self, data, skill, forgets, preload = False):  # (Line 306)
        """ Helper function for fitting data. """
```
**What it does:** Train model for a single skill
**Arguments:**
- `data`: Preprocessed data for this skill
- `skill`: Skill name
- `forgets`: Include forgetting?
- `preload`: Skip EM?

```python
        num_learns = len(data["resource_names"])  # (Line 307)
        num_gs = len(data["gs_names"])
```
**What it does:** Count resources and subparts

```python
        self._check_manual_param_init(num_learns, num_gs, skill)  # (Line 309)
```
**What it does:** Validate user's initial parameters (if any)

```python
        num_fit_initializations = self.num_fits  # (Line 310)
        best_likelihood = float("-inf")
        best_model = None
```
**What it does:** Initialize tracking for best EM run

```python
        for i in range(num_fit_initializations):  # (Line 313)
            fitmodel = random_model_uni.random_model_uni(num_learns, num_gs, rand=self.rand)
```
**What it does:** 
1. Run EM num_fits times (default=5)
2. Start each with random initialization
3. Keep the one with highest likelihood

```python
            optional_args = {'fixed': {}}  # (Line 314)
            if forgets:                    # (Line 315)
                fitmodel["forgets"] = self.rand.uniform(size = fitmodel["forgets"].shape)
```
**What it does:** If forgets=True, add random forgets; else it's 0

```python
            if not preload:                # (Line 324)
                fitmodel, log_likelihoods = EM_fit.EM_fit(fitmodel, data, parallel = self.parallel, **optional_args)
                if log_likelihoods[-1] > best_likelihood:
                    best_likelihood = log_likelihoods[-1]
                    best_model = fitmodel
            else:
                best_model = fitmodel
```
**What it does:**
1. If preload=False: Run EM algorithm
2. Track best likelihood
3. If preload=True: Skip EM, just use initialized model

```python
        fit_model = best_model            # (Line 330)
        fit_model["learns"] = fit_model["As"][:, 1, 0]  # (Lines 331-332)
        fit_model["forgets"] = fit_model["As"][:, 0, 1]
```
**What it does:** Extract learns/forgets from transition matrix A

```python
        fit_model["prior"] = fit_model["pi_0"][1][0]  # (Line 333)
```
**What it does:** Extract prior from initial state distribution

```python
        fit_model["resource_names"] = data["resource_names"]  # (Lines 334-335)
        fit_model["gs_names"] = data["gs_names"]
```
**What it does:** Store resource/subpart names for later use

```python
        return fit_model  # (Line 336)
```
**Returns:** Trained model dict for this skill

---

## LINES 338-342: `_predict()` and `_evaluate()` METHODS

```python
    def _predict(self, model, data):      # (Line 338)
        """ Helper function for predicting. """
        return predict_onestep.run(model, data)  # (Line 339)
```
**What it does:** Wrapper around predict_onestep.run()

```python
    def _evaluate(self, all_data, metric):  # (Line 341)
        """ Helper function for evaluating. """
        per_skill = []
        true, pred = [], []
        for skill in all_data:
            correct_predictions, state_predictions = self._predict(self.fit_model[skill], all_data[skill])
            real_data = all_data[skill]['data']
            true = np.append(true, real_data.sum(axis = 0))
            pred = np.append(pred, correct_predictions)
        true = true - 1
        try:
            res = [m(true, pred) for m in metric]
        except ValueError:
            res = [m(true, pred.round(0)) for m in metric]
        return res
```
**What it does:** 
1. Get predictions for all skills
2. Extract true labels
3. Compute metric(s)

---

## SUMMARY: CLASS METHOD FLOW

```
Model.py Flow:

1. __init__()
   ├─ Initialize: fit_model=None, manual_param_init=False
   ├─ Validate arguments
   └─ Set defaults (parallel, num_fits, seed, etc.)

2. fit(data_path or data)
   └─ Calls partial_fit()

3. partial_fit()
   ├─ _data_helper() → Convert CSV → compact arrays
   └─ For each skill:
      └─ _fit() → Run EM_fit.EM_fit() multiple times
         └─ Returns best trained model

4. predict(test_data)
   ├─ _data_helper() → Convert test CSV → compact arrays
   ├─ For each skill:
   │  └─ _predict() → Calls predict_onestep.run()
   └─ Returns DataFrame with correct_predictions, state_predictions

5. evaluate(test_data, metric)
   ├─ predict() to get predictions
   ├─ Compute metric (AUC, RMSE, accuracy)
   └─ Return metric value

6. coef_ (property)
   └─ Extract learned parameters for all skills

7. params()
   └─ Format coef_ as DataFrame

8. save/load
   └─ Serialize/deserialize model
```

---

## KEY INSIGHTS

### Parameter Storage Structure
```python
self.fit_model = {
    'Fraction': {
        'learns': array([0.24, 0.35]),      # Per resource
        'forgets': array([0.01, 0.02]),     # Per resource
        'guesses': array([0.25, 0.30]),     # Per subpart
        'slips': array([0.05, 0.08]),       # Per subpart
        'prior': 0.453,                     # Scalar
        'As': array([[...]]),               # Transition matrices
        'emissions': array([...]),          # Emission matrices
        'pi_0': array([...]),               # Initial state distribution
        'resource_names': {1: 'template_1', 2: 'template_2'},
        'gs_names': {0: 'problem_1', 1: 'problem_2'}
    },
    'Algebra': {...},
    ...
}
```

### Data Flow
```
User CSV
  ↓
fit(data_path='file.csv')
  ↓
_data_helper() → data_helper.convert_data()
  ↓
Compact format: {data, resources, starts, lengths, ...}
  ↓
_fit() → EM_fit.EM_fit() [E-step + M-step loop]
  ↓
self.fit_model[skill] = trained parameters
  ↓
predict(test_data)
  ↓
_predict() → predict_onestep.run() [E-step only]
  ↓
DataFrame with predictions
```

### Design Patterns
1. **Wrapper methods:** Model.py methods wrap internal modules
2. **Separation of concerns:** Data prep, training, prediction are separate
3. **Per-skill training:** Each skill gets its own model
4. **Multiple initializations:** Run EM multiple times, keep best
5. **Property decorators:** coef_ acts like attribute, not method

