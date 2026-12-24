# Project 5: LightGBM on SageMaker to predict a portfolio's return

**English** · [Português](README.pt-BR.md)

The course's request: the finance department has the history of the returns of each asset in a portfolio and the return of the portfolio, which ranged from 0 to 9% over the years, and the board wants to know within 48 hours whether it is possible to build a model that takes the asset returns and predicts the portfolio's. The lesson uses the "pretrained" LightGBM from SageMaker JumpStart, with fine-tuning, hyperparameter search (AMT) and an endpoint, reaches 95.28% accuracy and answers yes.

The course asks you not to run it, because the instances are not free. I ran on my machine what SageMaker would do, with the training script read from the JumpStart public bucket. The cloud code is in [`sagemaker_jumpstart.py`](sagemaker_jumpstart.py), **not executed**.

![The first rows of the course test set](figures/course-portfolio.png)

## Results

- The portfolio data is MNIST. The 784 columns of "asset returns" are the pixels of 28 x 28 images, and the "portfolio return" from 0 to 9 is the digit drawn. The CSVs in the material are the first 50,000 MNIST training images and the 10,000 test images, with each pixel divided by 256: I rebuilt both from the public MNIST and they come out with the same SHA-256 as the course files. The 95% says that a LightGBM recognizes digits; about portfolios, it says nothing.
- The "pretrained model" is a 240-byte JSON. The `lightgbm-classification-model` artifact only contains `{"problem_type": "multi-class classification"}`. The JumpStart training script only uses the input model as a starting point if it has a `__models_info__.json` saying it was already trained; it does not, so training starts from scratch. There is no transfer learning.
- The hyperparameter search made the model worse. The course ranges put `num_boost_round` between 2 and 30, against the 500 rounds of the default training the course itself defines. Redoing the search locally (10 trials, 3 seeds), accuracy lands between 95.0% and 96.3%, in line with the lesson's 95.28%, and the best trial of each search ends up with 18 to 27 rounds, close to the ceiling. With no search at all, the course default gives 97.2%; with a learning rate of 0.1 and early stopping, 97.9%.
- With market data, the problem is arithmetic, and a tree gets the arithmetic wrong. In a portfolio of 58 B3 stocks with known weights, the day's return is the sum of the weighted returns: linear regression recovers the weights with an error of 1e-16. LightGBM, trained from 2014 to 2019, misses by 0.61 p.p. per day in root mean square from 2020 to 2026 and by 12.4 p.p. in the session of October 26, 2026, when the Ibovespa fell 13.88%.
- On the Ibovespa, the tree does not leave the range it saw in training. From 2014 to 2019 the index moved between -8.8% and +6.6% in a day; from 2020 on, 10 sessions fell outside that range. Linear regression refit every quarter has an RMSE of 0.20 p.p. and an R² of 0.98; LightGBM, 0.62 p.p. and 0.84, with a 9.0 p.p. error on March 12, 2020.
- The cost risk is the endpoint, not the training. The course search took 6 min 58 s with up to 2 training jobs in parallel: at most US$ 0.05 of `ml.m5.xlarge`. The endpoint costs US$ 0.23 per hour; left running for 30 days, US$ 166. The course notebook only deletes it in the last cell.

![The course search against the default](figures/course-search.png)

![Predicted Ibovespa return, 2020 to 2026](figures/ibov-predicted.png)

## Regression or classification?

The lessons justify classification because the target has 10 integer values. For digits, that is the right choice. For portfolio returns, it is not: returns are continuous, half of the Ibovespa sessions are down days, and 4% fall between 3% and 5%, an ordering that classification ignores. If the company knows the weights, it does not even need a model. If it does not, a linear regression estimates the weights, because a portfolio's return is a linear combination of the asset returns.

"Simulating the best allocation", as the request puts it, does not come out of this model either: it takes the returns of the same day. Choosing weights requires estimating the assets' future return and risk, which is portfolio optimization.

## What changed in the cloud code

[`sagemaker_jumpstart.py`](sagemaker_jumpstart.py) follows the course's SDK 2.x API. I checked with SDK 2.257.9 that the estimator and the tuner build with these arguments. The JumpStart `retrieve` calls require AWS credentials, so I checked the image, script and artifact URIs in the `specs_v2.1.6.json` of the public bucket.

- bucket with the account id taken from STS, instead of hard-coded;
- validation in its own channel, with the 10,000 MNIST training images the course does not use, instead of the 20% the JumpStart script samples;
- search ranges with 200 to 3,000 rounds and a learning rate of 0.01 to 0.3;
- metric regex restricted to validation (`val's multi_logloss`). The course's, `multi_logloss: ([0-9\.]+)`, also matches the training loss the script prints on the same line. Without running it there is no way to know which of the two SageMaker picks up; with the new regex there is no doubt;
- endpoint deleted in a `finally` block.

## Files

| file | what it does |
|---|---|
| [`lightgbm-portfolio.ipynb`](lightgbm-portfolio.ipynb) | the executed project: the data, JumpStart from the inside, the training redone, cost and the question with market data |
| [`course_mnist.py`](course_mnist.py) | downloads MNIST (11 MB), checks the SHA-256 and rebuilds the course CSVs; `--channels` writes train, validation and test for SageMaker |
| [`lightgbm_jumpstart.py`](lightgbm_jumpstart.py) | the JumpStart training on the local machine: same split, same parameters, Optuna search in the course ranges |
| [`portfolio_returns.py`](portfolio_returns.py) | daily returns of the stocks and the Ibovespa, known-weight portfolio, fixed and rolling-window regression, LightGBM |
| [`sagemaker_jumpstart.py`](sagemaker_jumpstart.py) | the SageMaker flow (not executed) |
| [`test_lightgbm_portfolio.py`](test_lightgbm_portfolio.py) | 13 tests: rebuilt CSV equal to the course's, JumpStart split, micro F1 equal to accuracy, weights recovered, tree stuck in the training range |
| `data/daily_prices.csv.gz` | adjusted prices of 81 stocks, the Ibovespa and the dollar, from 2014 to 2026, from [Lastro](https://gabrielricardo1.github.io/lastro/) (built from B3's COTAHIST) |
| `data/sagemaker_prices.json` | training and endpoint prices from the Price List API |

## How to run

```
python course_mnist.py         # downloads MNIST to data/mnist/
python -m pytest
jupyter lab lightgbm-portfolio.ipynb
```

The notebook trains LightGBM several times on the 40,000 images; here it took from 15 minutes to half an hour, depending on the machine.

## Limitations

- Nothing ran on AWS. The 95.28% accuracy of the SageMaker search is the one in the course notebook; the others come from the local reproduction, with LightGBM 4.7 instead of the 3.3.3 that JumpStart installs.
- The local search uses Optuna's TPE instead of AMT's Bayesian optimizer, with the same ranges and the same number of trials.
- The search cost ceiling comes from the course's wall-clock time; the billed time of each training job does not appear in the notebook.
- On the Ibovespa, only the 58 stocks with a price on every day since 2014 are included, and the index's theoretical portfolio has stocks outside that list. That is why not even the regression reaches an R² of 1.
