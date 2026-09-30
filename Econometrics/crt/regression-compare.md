```python
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import statsmodels.api as sm
from sklearn.linear_model import LassoCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
```


```python
def read_dataset(path: str) -> pd.DataFrame:
    data = pd.read_csv(path)
    return data 

dataset_1 = read_dataset("bond_and_stock_data.csv")
dataset_2 = read_dataset("fin_data_set.csv")
```

### Basic Analysis and feature extractions + clean

Define the regression target and feature matrix for each dataset, then drop incomplete rows.
`StandardScaler` is fit on the **training** split only (see the comparison cell), so there is no leakage into the test metrics.



```python
dataset_1.head(5)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Date</th>
      <th>13W_TB</th>
      <th>5Y_TBY</th>
      <th>10Y_TBY</th>
      <th>30Y_TBY</th>
      <th>DWJ</th>
      <th>Year</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1/5/2016</td>
      <td>0.322581</td>
      <td>-0.006340</td>
      <td>0.001336</td>
      <td>0.007023</td>
      <td>0.000567</td>
      <td>2016</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1/6/2016</td>
      <td>0.000000</td>
      <td>-0.042923</td>
      <td>-0.031584</td>
      <td>-0.023580</td>
      <td>-0.014695</td>
      <td>2016</td>
    </tr>
    <tr>
      <th>2</th>
      <td>1/7/2016</td>
      <td>-0.073171</td>
      <td>-0.023030</td>
      <td>-0.011024</td>
      <td>-0.004762</td>
      <td>-0.023211</td>
      <td>2016</td>
    </tr>
    <tr>
      <th>3</th>
      <td>1/8/2016</td>
      <td>0.000000</td>
      <td>-0.021092</td>
      <td>-0.010683</td>
      <td>-0.002051</td>
      <td>-0.010152</td>
      <td>2016</td>
    </tr>
    <tr>
      <th>4</th>
      <td>1/11/2016</td>
      <td>-0.078947</td>
      <td>-0.001267</td>
      <td>0.013146</td>
      <td>0.012329</td>
      <td>0.003188</td>
      <td>2016</td>
    </tr>
  </tbody>
</table>
</div>




```python
dataset_1.describe()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>13W_TB</th>
      <th>5Y_TBY</th>
      <th>10Y_TBY</th>
      <th>30Y_TBY</th>
      <th>DWJ</th>
      <th>Year</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>1507.000000</td>
      <td>1507.000000</td>
      <td>1507.000000</td>
      <td>1507.000000</td>
      <td>1507.000000</td>
      <td>1507.000000</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>0.001380</td>
      <td>0.000790</td>
      <td>0.000375</td>
      <td>0.000008</td>
      <td>0.000572</td>
      <td>2018.505640</td>
    </tr>
    <tr>
      <th>std</th>
      <td>0.310771</td>
      <td>0.044991</td>
      <td>0.036165</td>
      <td>0.024522</td>
      <td>0.012023</td>
      <td>1.706309</td>
    </tr>
    <tr>
      <th>min</th>
      <td>-10.333333</td>
      <td>-0.313808</td>
      <td>-0.293201</td>
      <td>-0.228807</td>
      <td>-0.129265</td>
      <td>2016.000000</td>
    </tr>
    <tr>
      <th>25%</th>
      <td>-0.011765</td>
      <td>-0.016984</td>
      <td>-0.013778</td>
      <td>-0.010541</td>
      <td>-0.003128</td>
      <td>2017.000000</td>
    </tr>
    <tr>
      <th>50%</th>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>-0.000540</td>
      <td>0.000865</td>
      <td>2019.000000</td>
    </tr>
    <tr>
      <th>75%</th>
      <td>0.012284</td>
      <td>0.016779</td>
      <td>0.013193</td>
      <td>0.010507</td>
      <td>0.005401</td>
      <td>2020.000000</td>
    </tr>
    <tr>
      <th>max</th>
      <td>2.333333</td>
      <td>0.431235</td>
      <td>0.498998</td>
      <td>0.300961</td>
      <td>0.113650</td>
      <td>2021.000000</td>
    </tr>
  </tbody>
</table>
</div>




```python
dataset_2.head(5)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Year</th>
      <th>Quarter</th>
      <th>Yr_Qtr</th>
      <th>Risk_F_R</th>
      <th>Coke_Q_EX_R</th>
      <th>Dow_Q_EX_R</th>
      <th>Pepsi_Q_EX_R</th>
      <th>REV_Q_R</th>
      <th>T_Bill_13W_R</th>
      <th>Coke_Q_R</th>
      <th>...</th>
      <th>DOW_Q_P</th>
      <th>Pepsi_Q_P</th>
      <th>GOOG_Q_EX_R</th>
      <th>BAC_Q_EX_R</th>
      <th>PFE_Q_EX_R</th>
      <th>WMT_Q_EX_R</th>
      <th>HD_Q_EX_R</th>
      <th>XOM_Q_EX_R</th>
      <th>GE_Q_EX_R</th>
      <th>SBUX_Q_EX_R</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>2016</td>
      <td>2</td>
      <td>2016_2</td>
      <td>0.000600</td>
      <td>-0.019248</td>
      <td>0.036455</td>
      <td>0.065220</td>
      <td>0.122252</td>
      <td>0.240</td>
      <td>-0.018648</td>
      <td>...</td>
      <td>18432.24</td>
      <td>92.683632</td>
      <td>0.108749</td>
      <td>-0.002032</td>
      <td>0.137289</td>
      <td>0.098612</td>
      <td>0.037236</td>
      <td>0.014078</td>
      <td>0.019755</td>
      <td>0.035379</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2016</td>
      <td>3</td>
      <td>2016_3</td>
      <td>0.000737</td>
      <td>-0.020989</td>
      <td>-0.016461</td>
      <td>-0.009568</td>
      <td>-0.078516</td>
      <td>0.295</td>
      <td>-0.020252</td>
      <td>...</td>
      <td>18142.42</td>
      <td>91.865227</td>
      <td>0.019749</td>
      <td>0.143278</td>
      <td>-0.134009</td>
      <td>-0.034597</td>
      <td>-0.113616</td>
      <td>-0.056043</td>
      <td>-0.058955</td>
      <td>-0.083342</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2016</td>
      <td>4</td>
      <td>2016_4</td>
      <td>0.001250</td>
      <td>-0.012537</td>
      <td>0.093647</td>
      <td>-0.025991</td>
      <td>-0.115113</td>
      <td>0.500</td>
      <td>-0.011287</td>
      <td>...</td>
      <td>19864.09</td>
      <td>89.592361</td>
      <td>0.014364</td>
      <td>0.375962</td>
      <td>0.009360</td>
      <td>-0.041272</td>
      <td>0.132350</td>
      <td>0.014507</td>
      <td>0.027050</td>
      <td>0.044082</td>
    </tr>
    <tr>
      <th>3</th>
      <td>2017</td>
      <td>1</td>
      <td>2017_1</td>
      <td>0.001950</td>
      <td>0.045220</td>
      <td>0.052239</td>
      <td>0.097087</td>
      <td>-0.030928</td>
      <td>0.780</td>
      <td>0.047170</td>
      <td>...</td>
      <td>20940.51</td>
      <td>98.465363</td>
      <td>0.135062</td>
      <td>0.032111</td>
      <td>0.077961</td>
      <td>0.132794</td>
      <td>0.139568</td>
      <td>-0.019752</td>
      <td>-0.018071</td>
      <td>0.090601</td>
    </tr>
    <tr>
      <th>4</th>
      <td>2017</td>
      <td>2</td>
      <td>2017_2</td>
      <td>0.002632</td>
      <td>0.068451</td>
      <td>0.042763</td>
      <td>0.033834</td>
      <td>0.064049</td>
      <td>1.053</td>
      <td>0.071083</td>
      <td>...</td>
      <td>21891.12</td>
      <td>102.056030</td>
      <td>0.024455</td>
      <td>0.034181</td>
      <td>-0.015576</td>
      <td>0.068467</td>
      <td>-0.038735</td>
      <td>-0.013094</td>
      <td>-0.111772</td>
      <td>-0.100162</td>
    </tr>
  </tbody>
</table>
<p>5 rows × 24 columns</p>
</div>




```python
dataset_2.describe()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Year</th>
      <th>Quarter</th>
      <th>Risk_F_R</th>
      <th>Coke_Q_EX_R</th>
      <th>Dow_Q_EX_R</th>
      <th>Pepsi_Q_EX_R</th>
      <th>REV_Q_R</th>
      <th>T_Bill_13W_R</th>
      <th>Coke_Q_R</th>
      <th>Dow_Q_R</th>
      <th>...</th>
      <th>DOW_Q_P</th>
      <th>Pepsi_Q_P</th>
      <th>GOOG_Q_EX_R</th>
      <th>BAC_Q_EX_R</th>
      <th>PFE_Q_EX_R</th>
      <th>WMT_Q_EX_R</th>
      <th>HD_Q_EX_R</th>
      <th>XOM_Q_EX_R</th>
      <th>GE_Q_EX_R</th>
      <th>SBUX_Q_EX_R</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>22.000000</td>
      <td>22.000000</td>
      <td>22.000000</td>
      <td>22.000000</td>
      <td>22.000000</td>
      <td>22.000000</td>
      <td>22.000000</td>
      <td>22.000000</td>
      <td>22.000000</td>
      <td>22.000000</td>
      <td>...</td>
      <td>22.000000</td>
      <td>22.000000</td>
      <td>22.000000</td>
      <td>22.000000</td>
      <td>22.000000</td>
      <td>22.000000</td>
      <td>22.000000</td>
      <td>22.000000</td>
      <td>22.000000</td>
      <td>22.000000</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>2018.500000</td>
      <td>2.500000</td>
      <td>0.002453</td>
      <td>0.018713</td>
      <td>0.031860</td>
      <td>0.028220</td>
      <td>0.005679</td>
      <td>0.981273</td>
      <td>0.021166</td>
      <td>0.034313</td>
      <td>...</td>
      <td>25869.925455</td>
      <td>116.070907</td>
      <td>0.070253</td>
      <td>0.068414</td>
      <td>0.024950</td>
      <td>0.043352</td>
      <td>0.055514</td>
      <td>0.004879</td>
      <td>-0.016577</td>
      <td>0.036742</td>
    </tr>
    <tr>
      <th>std</th>
      <td>1.654719</td>
      <td>1.101946</td>
      <td>0.002198</td>
      <td>0.068171</td>
      <td>0.064130</td>
      <td>0.071078</td>
      <td>0.120533</td>
      <td>0.879067</td>
      <td>0.068587</td>
      <td>0.063778</td>
      <td>...</td>
      <td>4759.782838</td>
      <td>21.087574</td>
      <td>0.099395</td>
      <td>0.151447</td>
      <td>0.066571</td>
      <td>0.079620</td>
      <td>0.098304</td>
      <td>0.144545</td>
      <td>0.189552</td>
      <td>0.104025</td>
    </tr>
    <tr>
      <th>min</th>
      <td>2016.000000</td>
      <td>1.000000</td>
      <td>0.000008</td>
      <td>-0.207546</td>
      <td>-0.138614</td>
      <td>-0.159137</td>
      <td>-0.172505</td>
      <td>0.003000</td>
      <td>-0.207321</td>
      <td>-0.138389</td>
      <td>...</td>
      <td>18142.420000</td>
      <td>89.592361</td>
      <td>-0.134850</td>
      <td>-0.262989</td>
      <td>-0.134009</td>
      <td>-0.169629</td>
      <td>-0.113616</td>
      <td>-0.241417</td>
      <td>-0.453498</td>
      <td>-0.123222</td>
    </tr>
    <tr>
      <th>25%</th>
      <td>2017.000000</td>
      <td>2.000000</td>
      <td>0.000212</td>
      <td>-0.001345</td>
      <td>0.002681</td>
      <td>-0.017688</td>
      <td>-0.073377</td>
      <td>0.084750</td>
      <td>-0.000653</td>
      <td>0.003773</td>
      <td>...</td>
      <td>23573.717500</td>
      <td>99.363030</td>
      <td>0.020926</td>
      <td>-0.000620</td>
      <td>-0.014784</td>
      <td>0.002541</td>
      <td>-0.016463</td>
      <td>-0.075973</td>
      <td>-0.110385</td>
      <td>-0.061801</td>
    </tr>
    <tr>
      <th>50%</th>
      <td>2018.500000</td>
      <td>2.500000</td>
      <td>0.002291</td>
      <td>0.027616</td>
      <td>0.038705</td>
      <td>0.035199</td>
      <td>-0.019759</td>
      <td>0.916500</td>
      <td>0.031881</td>
      <td>0.040893</td>
      <td>...</td>
      <td>25782.290000</td>
      <td>112.559193</td>
      <td>0.091325</td>
      <td>0.034695</td>
      <td>0.021888</td>
      <td>0.064976</td>
      <td>0.047607</td>
      <td>-0.015579</td>
      <td>-0.015188</td>
      <td>0.036607</td>
    </tr>
    <tr>
      <th>75%</th>
      <td>2020.000000</td>
      <td>3.000000</td>
      <td>0.004249</td>
      <td>0.059577</td>
      <td>0.063262</td>
      <td>0.073984</td>
      <td>0.107702</td>
      <td>1.699750</td>
      <td>0.060140</td>
      <td>0.066848</td>
      <td>...</td>
      <td>27000.740000</td>
      <td>131.043808</td>
      <td>0.129763</td>
      <td>0.142102</td>
      <td>0.077802</td>
      <td>0.075829</td>
      <td>0.127324</td>
      <td>0.052292</td>
      <td>0.026149</td>
      <td>0.117371</td>
    </tr>
    <tr>
      <th>max</th>
      <td>2021.000000</td>
      <td>4.000000</td>
      <td>0.005920</td>
      <td>0.130404</td>
      <td>0.131231</td>
      <td>0.144806</td>
      <td>0.246509</td>
      <td>2.368000</td>
      <td>0.130411</td>
      <td>0.131351</td>
      <td>...</td>
      <td>35819.560000</td>
      <td>160.515350</td>
      <td>0.312880</td>
      <td>0.375962</td>
      <td>0.137289</td>
      <td>0.223797</td>
      <td>0.214710</td>
      <td>0.407662</td>
      <td>0.440557</td>
      <td>0.219555</td>
    </tr>
  </tbody>
</table>
<p>8 rows × 23 columns</p>
</div>




```python
dataset_2.columns
```




    Index(['Year', 'Quarter', 'Yr_Qtr', 'Risk_F_R', 'Coke_Q_EX_R', 'Dow_Q_EX_R',
           'Pepsi_Q_EX_R', 'REV_Q_R', 'T_Bill_13W_R', 'Coke_Q_R', 'Dow_Q_R',
           'Pepsi_Q_R', 'REV', 'Coke_Q_P', 'DOW_Q_P', 'Pepsi_Q_P', 'GOOG_Q_EX_R',
           'BAC_Q_EX_R', 'PFE_Q_EX_R', 'WMT_Q_EX_R', 'HD_Q_EX_R', 'XOM_Q_EX_R',
           'GE_Q_EX_R', 'SBUX_Q_EX_R'],
          dtype='str')




```python
# dataset_1: y = DWJ, x = remaining columns (exclude Date)
TARGET_1 = "DWJ"
feature_1 = [c for c in dataset_1.columns if c not in (TARGET_1, "Date")]

# dataset_2: y = Pepsi_Q_P
TARGET_2 = "Pepsi_Q_P"
feature_2 = ["GOOG_Q_EX_R", "PFE_Q_EX_R", "XOM_Q_EX_R"]

# extract + clean (dropna); scaling is done on the training fold only
df1 = dataset_1[[TARGET_1] + feature_1].dropna(how="any").reset_index(drop=True)
y1 = df1[TARGET_1]
x1 = df1[feature_1]

df2 = dataset_2[[TARGET_2] + feature_2].dropna(how="any").reset_index(drop=True)
y2 = df2[TARGET_2]
x2 = df2[feature_2]

print("dataset_1 features:", feature_1)
print("dataset_1:", y1.shape, x1.shape)
print("dataset_2 features:", feature_2)
print("dataset_2:", y2.shape, x2.shape)
x1.head(), x2.head()

```

    dataset_1 features: ['13W_TB', '5Y_TBY', '10Y_TBY', '30Y_TBY', 'Year']
    dataset_1: (1507,) (1507, 5)
    dataset_2 features: ['GOOG_Q_EX_R', 'PFE_Q_EX_R', 'XOM_Q_EX_R']
    dataset_2: (22,) (22, 3)





    (     13W_TB    5Y_TBY   10Y_TBY   30Y_TBY  Year
     0  0.322581 -0.006340  0.001336  0.007023  2016
     1  0.000000 -0.042923 -0.031584 -0.023580  2016
     2 -0.073171 -0.023030 -0.011024 -0.004762  2016
     3  0.000000 -0.021092 -0.010683 -0.002051  2016
     4 -0.078947 -0.001267  0.013146  0.012329  2016,
        GOOG_Q_EX_R  PFE_Q_EX_R  XOM_Q_EX_R
     0     0.108749    0.137289    0.014078
     1     0.019749   -0.134009   -0.056043
     2     0.014364    0.009360    0.014507
     3     0.135062    0.077961   -0.019752
     4     0.024455   -0.015576   -0.013094)



### Plan: Compare between OLS and LASSO


```python
def _as_xy(y, x):
    """Normalize y/x into Series / DataFrame. Assumes inputs are already clean."""
    if isinstance(x, pd.Series):
        x = x.to_frame()
    elif not isinstance(x, pd.DataFrame):
        x = pd.DataFrame(np.asarray(x))

    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise ValueError("y must be 1-dimensional")
        y = y.iloc[:, 0]
    elif not isinstance(y, pd.Series):
        y = pd.Series(np.asarray(y).ravel(), name="y")

    return y, x


def run_ols(y, x):
    """Fit OLS with intercept. Expects clean, already-scaled x."""
    y, x = _as_xy(y, x)
    X = sm.add_constant(x, has_constant="add")
    result = sm.OLS(y, X).fit()

    y_hat = result.fittedvalues
    stats = {
        "r2": float(r2_score(y, y_hat)),
        "adj_r2": float(result.rsquared_adj),
        "mse": float(mean_squared_error(y, y_hat)),  # SSE/n, same definition as LASSO
        "pvalues": result.pvalues,
    }
    return result, stats


def run_lasso(y, x, cv=5, random_state=42):
    """Fit LassoCV. Expects clean, already-scaled x."""
    y, x = _as_xy(y, x)
    n, _ = x.shape

    result = LassoCV(cv=cv, random_state=random_state, max_iter=20000).fit(x, y)
    y_hat = result.predict(x)
    mse = float(mean_squared_error(y, y_hat))
    r2 = float(r2_score(y, y_hat))

    p = int(np.sum(result.coef_ != 0))
    adj_r2 = float(1 - (1 - r2) * (n - 1) / max(n - p - 1, 1))

    selected = x.columns[result.coef_ != 0].tolist()
    if selected:
        X_sel = sm.add_constant(x[selected], has_constant="add")
        ols_sel = sm.OLS(y, X_sel).fit()
        pvalues = ols_sel.pvalues
    else:
        pvalues = pd.Series(dtype=float)

    stats = {
        "r2": r2,
        "adj_r2": adj_r2,
        "mse": mse,
        "pvalues": pvalues,
    }
    return result, stats


def prepare_xy(y, x, test_size=0.3, random_state=42):
    """Train/test split, then fit_transform scaler on train only."""
    y, x = _as_xy(y, x)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state
    )
    scaler = StandardScaler()
    x_train_s = pd.DataFrame(
        scaler.fit_transform(x_train),
        columns=x.columns,
        index=x_train.index,
    )
    x_test_s = pd.DataFrame(
        scaler.transform(x_test),
        columns=x.columns,
        index=x_test.index,
    )
    return y_train, x_train_s, y_test, x_test_s, scaler


def eval_on_test(result, model_name, y_test, x_test):
    """Out-of-sample metrics using the same MSE definition for both models."""
    if model_name == "OLS":
        X_test = sm.add_constant(x_test, has_constant="add")
        y_hat = result.predict(X_test)
        # reuse training p-values from the fitted OLS result
        pvalues = result.pvalues
        n, p = x_test.shape[0], x_test.shape[1]
    else:
        y_hat = result.predict(x_test)
        selected = x_test.columns[result.coef_ != 0].tolist()
        p = len(selected)
        n = len(y_test)
        if selected:
            # p-values still come from training selected-feature OLS approximation
            pvalues = None  # filled by caller if needed
        else:
            pvalues = pd.Series(dtype=float)

    r2 = float(r2_score(y_test, y_hat))
    mse = float(mean_squared_error(y_test, y_hat))
    adj_r2 = float(1 - (1 - r2) * (n - 1) / max(n - p - 1, 1))
    return {"r2": r2, "adj_r2": adj_r2, "mse": mse, "pvalues": pvalues}

```

#### OLS vs LASSO comparison (out-of-sample)

Regularization is meant to improve **test** performance, not in-sample $R^2$.
Each dataset is split 70/30; the scaler is fit on the training fold only; metrics are computed on the held-out test fold.



```python
def comparison_table(ols_stats, lasso_stats) -> pd.DataFrame:
    rows = []
    for method, stats in (("OLS", ols_stats), ("LASSO", lasso_stats)):
        row = {
            "method": method,
            "r2": stats["r2"],
            "adj_r2": stats["adj_r2"],
            "mse": stats["mse"],
        }
        for name, p in stats["pvalues"].items():
            row[f"p_{name}"] = float(p)
        rows.append(row)
    return pd.DataFrame(rows).set_index("method")

def run_compare(y, x, label):
    y_train, x_train, y_test, x_test, _ = prepare_xy(y, x)

    ols_res, _ = run_ols(y_train, x_train)
    lasso_res, lasso_train_stats = run_lasso(y_train, x_train)

    # test metrics (same SSE/n MSE for both)
    ols_stats = eval_on_test(ols_res, "OLS", y_test, x_test)
    ols_stats["pvalues"] = ols_res.pvalues

    y_hat_l = lasso_res.predict(x_test)
    n, p = len(y_test), int(np.sum(lasso_res.coef_ != 0))
    r2 = float(r2_score(y_test, y_hat_l))
    mse = float(mean_squared_error(y_test, y_hat_l))
    adj_r2 = float(1 - (1 - r2) * (n - 1) / max(n - p - 1, 1))
    lasso_stats = {
        "r2": r2,
        "adj_r2": adj_r2,
        "mse": mse,
        "pvalues": lasso_train_stats["pvalues"],
    }

    compare = comparison_table(ols_stats, lasso_stats)
    print(f"{label}: OLS vs LASSO (test set)")
    print(f"train n={len(y_train)}, test n={len(y_test)}, "
          f"LASSO non-zero={int(np.sum(lasso_res.coef_ != 0))}")
    display(compare.round(6))
    return compare, ols_stats, lasso_stats
    
compare_1, ols_stats_1, lasso_stats_1 = run_compare(y1, x1, "Dataset 1")
compare_2, ols_stats_2, lasso_stats_2 = run_compare(y2, x2, "Dataset 2")
```

    Dataset 1: OLS vs LASSO (test set)
    train n=1054, test n=453, LASSO non-zero=3



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>r2</th>
      <th>adj_r2</th>
      <th>mse</th>
      <th>p_const</th>
      <th>p_13W_TB</th>
      <th>p_5Y_TBY</th>
      <th>p_10Y_TBY</th>
      <th>p_30Y_TBY</th>
      <th>p_Year</th>
    </tr>
    <tr>
      <th>method</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>OLS</th>
      <td>0.182255</td>
      <td>0.173108</td>
      <td>0.000115</td>
      <td>0.013290</td>
      <td>0.029002</td>
      <td>0.509927</td>
      <td>0.002162</td>
      <td>0.023404</td>
      <td>0.457336</td>
    </tr>
    <tr>
      <th>LASSO</th>
      <td>0.196318</td>
      <td>0.190949</td>
      <td>0.000113</td>
      <td>0.013448</td>
      <td>0.013483</td>
      <td>0.003747</td>
      <td>0.011867</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
  </tbody>
</table>
</div>


    Dataset 2: OLS vs LASSO (test set)
    train n=15, test n=7, LASSO non-zero=2



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>r2</th>
      <th>adj_r2</th>
      <th>mse</th>
      <th>p_const</th>
      <th>p_GOOG_Q_EX_R</th>
      <th>p_PFE_Q_EX_R</th>
      <th>p_XOM_Q_EX_R</th>
    </tr>
    <tr>
      <th>method</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>OLS</th>
      <td>-0.751115</td>
      <td>-2.502230</td>
      <td>838.084153</td>
      <td>0.0</td>
      <td>0.073135</td>
      <td>0.261888</td>
      <td>0.290492</td>
    </tr>
    <tr>
      <th>LASSO</th>
      <td>-0.188211</td>
      <td>-0.782316</td>
      <td>568.678011</td>
      <td>0.0</td>
      <td>0.070127</td>
      <td>NaN</td>
      <td>0.621206</td>
    </tr>
  </tbody>
</table>
</div>


#### Interpretation

A common mistake is to compare OLS and LASSO on **in-sample** $R^2$. OLS maximizes in-sample fit,
so it will usually look better there even when regularization helps on new data. The tables above use
**held-out test metrics** after scaling on the training fold only.

**Dataset 1 (`DWJ`)**

| method | test r2 | test adj_r2 | test mse |
|---|---:|---:|---:|
| OLS | 0.1823 | 0.1731 | 0.000115 |
| LASSO | 0.1963 | 0.1909 | 0.000113 |

On the test set, **LASSO is better**: higher $R^2$ and lower MSE, while keeping 3 non-zero slopes.
This matches the usual role of regularization — trade a little training fit for better generalization.

**Dataset 2 (`Pepsi_Q_P`)**

| method | test r2 | test adj_r2 | test mse |
|---|---:|---:|---:|
| OLS | -0.7511 | -2.5022 | 838.08 |
| LASSO | -0.1882 | -0.7823 | 568.68 |

Here $n = 22$ is very small for `LassoCV`. In this split LASSO selects 2 features.
**LASSO** looks stronger on the reported test stats, but both estimates are noisy with so few points.
Regularization is not guaranteed to win when the sample is tiny or the predictors are only weakly related to $y$.

**Takeaway:** the earlier in-sample comparison was misleading. With a proper train/test setup on dataset 1,
LASSO outperforms OLS on test $R^2$ and MSE, which is what regularization is designed to do.

