from algorithms.base import BaseTraining


class DQNTrain():
    def __init__(self, model, config, env):
        self.base = BaseTraining(model, config, env)

    def train(self):
        self.base.train()

    def test(self):
        return self.base.test()

    def test_daily(self):
        return self.base.test_daily()

    def test_forecast(self, forecast, price):
        return self.base.test_forecast(forecast, price)