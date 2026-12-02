# Causal models for injection moulding quality

This is the code from my MSc Data Science thesis at FAPS, FAU Erlangen-Nürnberg (September 2024 to February 2025): *Application and Validation of Causal Models in Manufacturing: A Case Study in Injection Molding*.

The question was simple: which process variables actually drive part quality in injection moulding, and can a model built on those causes also predict quality well? I worked with 303 production cycles from one injection moulding machine, each with 396 recorded variables, and used part weight as the quality measure. I took an expert-defined causal graph of the process, tested it against the data, estimated the effect of four process variables on part weight with several causal models, and then built prediction models on top of the graph that give an uncertainty range for every prediction.

The best model predicts part weight with R² 0.9989 and a mean percentage error of 0.019% (RMSE 0.024 g on parts of about 98.5 g). These are test set numbers: I trained on 242 cycles and tested on the other 61.

## How the work is built

The five notebooks follow the steps of the thesis and are meant to be run in order.

**1. Testing the expert graph.** The starting point is an expert-defined causal graph adapted from Borchardt et al. (2023). It links three machine settings (holding pressure, barrel temperature zone 6, transfer stroke) to four process measurements (cushion volume, dosing time, area cavity pressure, cavity pressure maximum) and those to part weight, 13 edges in total. The experts built it from process physics and their own feature importance analyses. I checked which conditional independencies the graph implies and whether the data agrees, using local Markov condition tests compared against all 40,320 permutations of the graph's node labels.

**2. Choosing between candidate graphs.** From the violations in step 1 I built two alternative graphs: G1 with all edges the tests suggested, and G2 with only two extra edges that also pass the test. I estimated the causal effects on all three. The expert graph G gives the same effects as G2 with fewer edges, and G2's extra edges are hard to justify physically, so I kept G for the rest of the work.

**3. Refutation tests.** I checked the effect estimates on G with three tests: a placebo treatment, an added random common cause, and a random subset of the data. The placebo brings each effect to zero, as it should, and the other two tests leave the estimates practically unchanged (p between 0.84 and 1.0).

**4. Comparing causal models.** I estimated the average effect of each of the four process variables on part weight with four approaches: backdoor regression in DoWhy, a structural causal model, a probabilistic causal model, and double machine learning. All of them agree on the direction: more cushion volume lowers part weight and higher cavity pressure maximum raises it. The size of the effect differs between methods.

**5. Prediction with uncertainty.** I used the graph for prediction in two ways. The structural and probabilistic causal models fit a linear mechanism per node and draw 1000 interventional samples for each test cycle, which gives a mean prediction and a spread. The double machine learning model uses a random forest, where the spread comes from the disagreement between its 100 trees. Results on the 61 test cycles:

| Model | R² | Mean % error | RMSE |
|---|---|---|---|
| Double machine learning (random forest) | 0.9989 | 0.019% | 0.024 g |
| Structural causal model | 0.9945 | 0.044% | 0.053 g |
| Probabilistic causal model | 0.9946 | 0.044% | 0.052 g |

The random forest is the most accurate. The two graph-based models are a little less precise but every prediction can be traced back through the causal graph, which is useful when someone on the shop floor asks why.

## How to run

You need Python 3.11, the graphviz program (the graph plots use it) and the packages in `requirements.txt`.

```
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp Data/Dataset.csv dataset.csv
jupyter lab
```

The notebooks read `./dataset.csv`, so copy the data file next to them first. Notebook 1 is slow because every graph test runs through all 40,320 permutations, a few minutes per test. The saved outputs in the notebooks are from my own runs.

## Data

`Data/Dataset.csv` is the public ProBayes dataset *Injection-Molding Production Data with Quality Labels (d-optimal Design of Experiment pattern)* from SKZ German Plastics Center and Fraunhofer IPA, published on [B2SHARE](https://b2share.eudat.eu/records/3f80952ce5ff4be88ae4cf6a3bdfe732). The cycles were run on a KraussMaffei 160-750PX in a d-optimal design that varied barrel temperature, mould temperature, injection speed and holding pressure. The parts are polypropylene "warpage shells" (Borealis HE125MO). I exported the original Parquet file to CSV and used it as published, with no cleaning or outlier removal. The notebooks use 8 of the 396 columns. The thesis text itself is not in this repository.

## Where I would take it next

Part weight is only one quality measure. With more time I would add warpage and surface quality as outcomes, use the full temperature and cavity pressure curves instead of single summary values, and try the same pipeline on other materials and machines.

## Sources

The expert graph is adapted from Borchardt et al. (2023), [doi:10.1016/j.procir.2023.06.159](https://www.sciencedirect.com/science/article/pii/S2212827123003736). The causal modelling uses [DoWhy](https://github.com/py-why/dowhy) and [DoubleML](https://docs.doubleml.org/). The code is under the MIT licence, see `LICENSE`.

```
@mastersthesis{raj2025causal,
  title  = {Application and Validation of Causal Models in Manufacturing: A Case Study in Injection Molding},
  author = {Rejin Raj},
  school = {Friedrich-Alexander-Universit{\"a}t Erlangen-N{\"u}rnberg},
  year   = {2025},
  type   = {Master's thesis}
}
```
