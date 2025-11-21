from algorithms.base import BaseTraining


class A2CTrain:
    def __init__(self, model, config, env):
        self.base = BaseTraining(model, config, env)

    def train(self):
        self.base.train()

    def test(self):
        return self.base.test()

    def test_forecast(self, forecast, price, start=0, end=0):
        return self.base.test_forecast(forecast, price, start, end)

    def load_model(self, model):
        return self.base.load_model(model)
        
