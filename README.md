## Implied volatility surface creation using deep neural network
### Project overview
This project deals with problems with quantitative finance, in particular, implied volatility surface construction. In derivatives valuation, implied volatility surface is a critical input component that is used in valuations of almost all instruments. For equity implied volatility surface, the surface is not observable in the market and must be derived from exchange-traded or over-the-counter option prices. Given a set of equity option prices across strikes and maturities, we need to build an implied volatility surface that is arbitrage-free and able to reprice the input option prices. There are various techniques used in the industry, such as the popular SABR or SVI models that can capture the volatility smile / skew and maintain arbitrage-free. However, in order to do so, these models rely on having high-quality input that are often provided by large financial institution and data vendors.

With the advancement of AI, I aim to use machine learning to overcome the high-quality data requirement. The goal is to train a deep neural network that accepts noisy exchanged-traded option prices across strikes and maturities and produces an arbitrage-free (butterfly and calendar arbitrage conditions) implied volatility surface efficiently. The model will not follow any parametric form and mostly data-driven, allowing us to capture the nuanced shape and dynamics of the volatility implied from the market. This project will serve as a Proof-of-Concept that can be further finetuned for production use.

### Exploratoray data analysis and preparation
It seems that the exchange data only has liquidity of near at-the-money / near maturity points and limited data beyond that. Therefore it is required to perform data imputation to fill in the missing points of a typical 50-150% strike range and of at least 2Y maturity. Standard SABR model is used for imputation in order to guide the network of plausible volatility shapes. Particularly,
- a fixed grid of strikes and maturities is created. Strikes range from 50% to 150% with 10% increment. Maturities (in days) are in this list [7  14  21  30  60  90 120 150 180 210 240 270 300 330 360 450 540 630 730]
- days which have good range of strike and maturity are identified; fit SABR to those dates, then regress some smooth functions against the SABR parameters
- fitted smooth functions are used to get SABR parameters for days where data imputation is needed
- once this is done, we have a set of data grids that contain real and synthetic option prices that can be used for model training

### Model architecture
The deep neural network we use here is a composite model of convoluted neural network and input convex neural network.
- Convoluted neural network (the encoder): it accepts a 2D grid of data and produces a latent state vector z. Its role is to encode the total variance surface into a vector z.
  - It has 3 convoluted layers followed by 3 batch normalization layers, followed by one dense layer and one final output dense layer.
- Input convex neural network (the decoder / function approximator): the purpose of the network is to ensure convexity of the network output, by enforcing positive weights. Convexity is needed because of the butterfly arbitrage condition where second derivatives of option price with respect to strike is non-negative. We also enforce positive weights on maturity so that we have monotonicity in maturity, due to calendar arbitrage condition.
  - It has 3 hidden layers of 64 output features. The weights for hidden layers are non-negative
  - We use linear layer for strike and maturity. Weights for maturity must be non-negative
  - The state vector z plus market data spot, interest rate and dividend yield are supplied to all layers
- The output of the composite model is the log of call option prices, because we may have very small target call prices.

### Analysis
The network was trained using the full set of available data as we would want to test the feasibility of having an AI model to achieve our goal. With the network definition above, hyperparameters for training are learning rates, optimizer's weight decay and batch sizes. The model was trained on a laptop with Nvidia GPU RTX 4060. Different combinations of these hyperparameters are used and it is found that a learning rate of 0.0005, default weight decay of 0, batch size of 64 will allow us to reach convergence after 150 epochs.

For validation, a seperate function is created to check the arbitrage conditions (second order derivatives wrt strike and first derivative wrt maturity). The results showed that the network managed to produce prices that are butterfly and calendar arbitrage-free, using techniques implemented in the input convex neural network. Unfortunately the average loss per sample still seems somewhat large, even after trying various combinations of learning rate, weight decay and batch sizes during training. Therefore, future work can include:
- Further investigation if the error is due to the nature of the noisy input or the synthetic SABR option prices
- Collect even more data, especially data on the wings to reduce the ratio of synthetic vs real prices
- Finetune the network architecture such as using more layers or more output features
- Use cirriculum training to find optimal solution

In conclusion, this experiment shows that it is feasible to use deep neural network to achieve the task of produce an arbitrage-free, data-driven implied volality surface based on noisy exchange option prices.
