from stable_baselines3.common.evaluation import evaluate_policy
import optuna
from optuna.samplers import TPESampler
from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_vec_env

from custom_environments.basic_env.basic_env import HouseEnv



class HyperparametersConfig:

    def __init__(self, model, env):
        self.model = model
        self.env = env

    def optimize_dqn(self, trial):
        """ Learning hyperparamters we want to optimise"""
        return {
            'seed': trial.suggest_int('seed', 1, 10, step=1, log=False),
            'gamma': trial.suggest_loguniform('gamma', 0.89, 0.99),
            'learning_rate': trial.suggest_loguniform('learning_rate', 1e-4, 1e-2),
            'train_freq': trial.suggest_int('train_freq', 1, 6, step=1, log=False),
            'batch_size': trial.suggest_int('batch_size', 32, 64, step=4, log=False)
        }

    def optimize_agent(self,trial):
        """ Train the model and optimize
            Optuna maximises the negative log likelihood, so we
            need to negate the reward here
        """
        model_params = self.optimize_dqn(trial)
        env = make_vec_env(lambda: HouseEnv(), n_envs=8, seed=0)
        if self.model == "DQN":
            model = DQN('MlpPolicy', env, verbose=0, **model_params)
        model.learn(100)
        mean_reward, _ = evaluate_policy(model, HouseEnv(), n_eval_episodes=10)

        return mean_reward

    def fine_tune(self):
        study = optuna.create_study(sampler=TPESampler(seed=2), direction="minimize")
        study.optimize(self.optimize_agent, n_trials=20, n_jobs=1)
        # params = {'seed': 4, 'gamma': 0.9096074761257353, 'learning_rate': 0.001731976251241777, 'train_freq': 2, 'batch_size': 40}
        # print()
        # if self.model == "DQN":
        # model = DQN('MlpPolicy', self.env, verbose=0, **params)

        return study.best_params
