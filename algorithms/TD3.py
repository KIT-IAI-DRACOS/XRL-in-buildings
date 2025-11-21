from algorithms.base import BaseTraining

class TD3Train():
    def __init__(self, model, config, env):
        self.base = BaseTraining(model, config, env)

    def train(self):
        self.base.train()

    def test(self):
        return self.base.test()

    def test_forecast(self, forecast, price):
        return self.base.test_forecast(forecast, price)

    def get_model(self):
        return self.base.get_model()

