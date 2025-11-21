from stable_baselines3.common.env_checker import check_env
import pandas as pd
import numpy as np
from stable_baselines3.common.callbacks import EvalCallback


class BaseTraining:

    def __init__(self, model, config, env):
        self.model = model
        self.config = config
        self.env = env
        self.featuresindex = config['MODEL_FEATURES']
        self.memoryBufferForPlotDQN = []
        self.eval_callback = EvalCallback(
            env,
            best_model_save_path="./logs/best_model",
            log_path="./logs/eval",
            eval_freq=5_000,    # every 5k steps
            n_eval_episodes=10,
            deterministic=True,
        )

        # check_env(env)

    def reading_file(self, path):
        mydata = pd.read_csv(path)
        return mydata

    def get_model(self):
        return self.model

    def preprocessing_data(self, file, load_forecast=None, price_forecast=None):
        mydata = self.reading_file(file)
        mydata = mydata.dropna()
        pmydata = pd.DataFrame(mydata)
        if load_forecast is not None:
            priceseries = pmydata['pricekWh'].values
            loadseries = pmydata['home'].values

            price_scaler = price_forecast['scaler']
            load_scaler = load_forecast['scaler']
        
            mydata['priceforecastvalue'] = price_scaler.fit_transform(priceseries.reshape(-1, 1))
            mydata['demandforecastvalue'] = load_scaler.fit_transform(loadseries.reshape(-1, 1))

            mydata['priceforecast'] = None
            mydata['demandforecast'] = None

        return mydata

    def split_date(self, data):
        lenData = len(data)
        trainingDataRatio = int(lenData * 0.8)
        return np.array(data[0:trainingDataRatio]), np.array(data[trainingDataRatio + 1: lenData - 1])

    def find_state(self, index, data, soc):
        net_demand = data[index][self.featuresindex.get('home')]
        # self.day, self.month, self.hour, self.isholiday, self.humidity, self.pressure, self.rainfall,
        # self.windspeed, self.current_battery_level
        state_dict = np.array(
            [data[index][self.featuresindex.get('pv15m')],
             data[index][self.featuresindex.get('battery')],
             data[index][self.featuresindex.get('pricekWh')],
             data[index][self.featuresindex.get('temperature')],
             soc,
             data[index][self.featuresindex.get('day')], data[index][self.featuresindex.get('month')],
             data[index][self.featuresindex.get('hour')],
             data[index][self.featuresindex.get('isholiday')], data[index][self.featuresindex.get('humidity15m')],
             data[index][self.featuresindex.get('pressure15m')],
             data[index][self.featuresindex.get('rainfall15m')], data[index][self.featuresindex.get('windspeed15m')]])
        return (state_dict, net_demand)  # 0- date time

    def forecast_find_state(self, index, data, soc, obs, price_forecast, load_forecast):
        net_demand = data[index][self.featuresindex.get('home')]
        pforecast = np.reshape(np.array(data[index][self.featuresindex.get('priceforecast')]), (1, 96, 1)) 
        lforecast = np.reshape(np.array(data[index][self.featuresindex.get('demandforecast')]), (1, 96, 1))
        
        
        pforecast = price_forecast['model'].predict(pforecast)
        lforecast = load_forecast['model'].predict(lforecast)

        pforecast = price_forecast['scaler'].inverse_transform(pforecast)
        lforecast = load_forecast['scaler'].inverse_transform(lforecast)

        pforecast = pforecast.flatten()
        lforecast = lforecast.flatten()

        obs['pv'] = np.array([data[index][self.featuresindex.get('pv15m')]], dtype=np.float32)
        obs['demand'] = np.array([data[index][self.featuresindex.get('home')]], dtype=np.float32)
        obs['battery'] = np.array([data[index][self.featuresindex.get('battery')]], dtype=np.float32)
        obs['price'] = np.array([data[index][self.featuresindex.get('pricekWh')]], dtype=np.float32)
        obs['soc'] = np.array([soc], dtype=np.float32)
        obs['temp'] = np.array([data[index][self.featuresindex.get('temperature')]], dtype=np.float32)
        obs['day'] = np.array([data[index][self.featuresindex.get('day')]], dtype=int)
        obs['month'] = np.array([data[index][self.featuresindex.get('month')]], dtype=int)
        obs['hour'] = np.array([data[index][self.featuresindex.get('hour')]], dtype=int)
        obs['isholiday'] = np.array([data[index][self.featuresindex.get('isholiday')]], dtype=int)
        # obs['humidity'] = np.array([data[index][self.featuresindex.get('humidity15m')]],
        #                            dtype=np.float32)
        obs['pressure'] = np.array([data[index][self.featuresindex.get('pressure15m')]],
                                   dtype=np.float32)
        obs['rainfall'] = np.array([data[index][self.featuresindex.get('rainfall15m')]],
                                   dtype=np.float32)
        obs['windspeed'] = np.array([data[index][self.featuresindex.get('windspeed15m')]],
                                    dtype=np.float32)
        obs['demandforecast'] = np.array([lforecast], dtype=np.float32)
        obs['priceforecast'] = np.array([pforecast], dtype=np.float32)

        return (obs, net_demand)  # 0- date time

    def calculate_reward(self, current, price, demand, pv, grid, new_soc, old_soc):
        if grid < 0:
            grid_multiplier = -1.0
        else:
            grid_multiplier = -0.5

        cost = grid * price * grid_multiplier
        
        if new_soc-old_soc == 0.0:
            return -0.05, cost * 0.1
        battery_power = current * 50.0
        # bes = (change * config["battery"]["capacity"] * config["battery"]["voltage"])
        effective_demand = pv - battery_power - demand

        if effective_demand < 0:
            multiplier = -1.0
        else:
            multiplier = -0.5

        effective_cost = price * effective_demand * multiplier

        weighted_reward = 0.1 * cost - 0.1 * effective_cost
        return weighted_reward, effective_cost

    def calculate_baseline_reward(self, price_of_electricity_from_grid, demand):
        """Function to calculate the baseline reward based on net demand, price of electricity from the grid"""
        if demand > 0:
            grid_multiplier = 1.0
        else:
            grid_multiplier = 0.5

        return price_of_electricity_from_grid * demand * grid_multiplier * 0.1

    def create_explanations_data(self, current_state, action, price, batterylevel, old_btrylvl, rewards, baselinrewards,
                                 data, cost, cumm_cost_battery, effective_cost, battery, pv, grid):
        return ({'demand': current_state,
                 'price': price,
                 'old_soc': old_btrylvl,
                 'new_soc': batterylevel,
                 'action': action,
                 'rewards': rewards,
                 'baselinerewards': baselinrewards,
                 'cost': cost,
                 'cummulative_cost_withoutbattery': cumm_cost_battery,
                 'pv': pv,
                 'effective_cost':effective_cost,
                 'actual battery': battery,
                 'grid': grid
                 })

    def store_testing_data(self, current_state, action, reward, next_state, price, old_battery_level,
                           new_battery_level, datetime, baseline_reward, cumm_cost, cumm_cost_baseline):
        self.memoryBufferForPlotDQN.append({
            "current_state": current_state,
            "price": price,
            "old_battery_level": old_battery_level,
            "new_battery_level": new_battery_level,
            "action": action,
            "reward": reward,
            "next_state": next_state,
            "cost": cumm_cost_baseline,
            "baseline_reward": baseline_reward,
            "datetime": datetime,
            "cumm_cost": cumm_cost
        })

    def split_shuffled_data(self, data):
        training_data = pd.DataFrame()
        testing_data = pd.DataFrame()

        i = 0
        while i < (len(data) - 192):
            training_data = pd.concat([training_data, data[i:i + 96]], ignore_index=True)
            testing_data = pd.concat([testing_data, data[i + 96:i + 192]], ignore_index=True)

            i = i + 192

        if i < len(data):
            training_data = pd.concat([training_data, data[i:]])

        splitted_data = pd.concat([training_data, testing_data])

        return self.split_date(splitted_data)

    def train(self, callback=""):
        if callback == "":
            self.model.learn(100000)
        else:
            self.model.learn(total_timesteps=100000, callback=self.eval_callback)

        mean = self.eval_callback.last_mean_reward
        print(f"Eval return: {mean:.2f} ")

    def load_model(self, model):
        self.model=model

    def test(self):
        preProcessedData = self.preprocessing_data(self.config['DATA_FILE'])
        training_data, testingData = self.split_date(preProcessedData)

        obs = self.env.reset()

        cumm_rewards = 0.0
        baseline_reward = 0.0
        cumm_cost = 0.0
        cumm_cost_withoutbattery = 0.0

        explanation_data = []
        obs = obs[0]
        old_soc = obs[4]
        # i=145
        for i in range(len(testingData) - 2):
            # while i<(len(testingData) - 2):
            #     i=i+1
            current_price = testingData[i][self.featuresindex.get('pricekWh')]
            obs, net_demand = self.find_state(i, testingData, old_soc)
            actionPrediction, _states = self.model.predict(obs)

            if self.config["rl_algorithm"] in self.config["box_action_rl"]:
                actionPrediction = actionPrediction
            else:
                actionPrediction = actionPrediction.min()

            obs, reward, terminated, done, info = self.env.step(actionPrediction)
            new_soc = obs[4]
            next_obs, next_demand = self.find_state(i + 1, testingData, new_soc)

            reward, eff_cost = self.calculate_reward(info['actionTaken'], current_price, net_demand,
                                                     testingData[i][self.featuresindex.get('pvwh15m')],
                                                     testingData[i][self.featuresindex.get('publicgrid15m')],
                                                     new_soc, old_soc)

            cumm_rewards += reward
            baseline_reward += self.calculate_baseline_reward(current_price, net_demand)

            cumm_cost += eff_cost
            cumm_cost_withoutbattery = baseline_reward * (-1.0)

            # if(cumm_cost>cumm_cost_withoutbattery):
            #     print("error")
            explanation_data.append(
                self.create_explanations_data(net_demand, info['actionTaken'], current_price, new_soc, old_soc,
                                              cumm_rewards,
                                              baseline_reward, testingData[i], cumm_cost, cumm_cost_withoutbattery, eff_cost, 
                                              testingData[i][self.featuresindex.get('battery')],
                                             testingData[i][self.featuresindex.get('pvwh15m')],
                                             testingData[i][self.featuresindex.get('publicgrid15m')]))

            self.store_testing_data(net_demand, info['actionTaken'], cumm_rewards, next_demand, current_price, old_soc,
                                    new_soc,
                                    testingData[i][self.featuresindex.get('pricekWh')], baseline_reward, cumm_cost,
                                    cumm_cost_withoutbattery)
            old_soc = new_soc
        self.model.save(self.config["saved_model_name"])

        return explanation_data

    def test_daily(self):
        preProcessedData = self.preprocessing_data(self.config['DATA_FILE'])
        training_data, testingData = self.split_date(preProcessedData)

        obs = self.env.reset()

        cumm_rewards = 0.0
        baseline_reward = 0.0
        cumm_cost = 0.0
        cumm_cost_withoutbattery = 0.0

        explanation_data = []
        obs = obs[0]
        old_soc = 100.0
        for i in range(len(testingData) - 2):
            current_price = testingData[i][self.featuresindex.get('pricekWh')]
            obs, net_demand = self.find_state(i, testingData, old_soc)
            actionPrediction, _states = self.model.predict(obs)

            if self.config["rl_algorithm"] in self.config["box_action_rl"]:
                actionPrediction = actionPrediction
            else:
                actionPrediction = actionPrediction.min()

            obs, rewards, terminated, done, info = self.env.step(actionPrediction)
            new_soc = obs[7]
            next_obs, next_demand = self.find_state(i + 1, testingData, new_soc)

            # rewards, eff_cost = self.calculate_reward(new_soc, old_soc, current_price, net_demand, testingData[i][self.featuresindex.get('pvwh15m')])

            cumm_rewards += rewards
            baseline_reward += self.calculate_baseline_reward(current_price, net_demand)

            cumm_cost += -rewards
            cumm_cost_withoutbattery += baseline_reward * (-1.0)

            if i % 96 == 0 and i > 0:
                explanation_data.append(
                    self.create_explanations_data(net_demand, info['actionTaken'], current_price, new_soc, old_soc,
                                                  cumm_rewards,
                                                  baseline_reward, testingData[i], cumm_cost, cumm_cost_withoutbattery, -rewards,
                                                 testingData[i][self.featuresindex.get('battery')], testingData[i][self.featuresindex.get('pv15m')], testingData[i][self.featuresindex.get('publicgrid15m')]))
                self.store_testing_data(net_demand, info['actionTaken'], cumm_rewards, next_demand, current_price,
                                        old_soc, new_soc,
                                        testingData[i][self.featuresindex.get('pricekWh')], baseline_reward, cumm_cost,
                                        cumm_cost_withoutbattery)
                cumm_rewards = 0.0
                baseline_reward = 0.0
                cumm_cost = 0.0
                cumm_cost_withoutbattery = 0.0

            old_soc = new_soc
        self.model.save(self.config["saved_model_name"])

        return explanation_data

    def create_dataset(self, series, time_step=1):
        X, y = [], []

        for i in range(len(series) - time_step - 1):
            X.append(series[i:(i + time_step), 0])
            y.append(series[i + time_step: i + time_step + 4, 0])
        return np.array(X), np.array(y)

    def create_prediction_dataset(self, training, test):
        print(f"test length {len(test)}")
        for test_index in range(len(test)):
            train_index = len(training) - 97 + test_index
            price = []
            load = []
            iteration  = 0
            while 0 < train_index < len(training) - 1:
                price.append(training[train_index][self.featuresindex.get('priceforecastvalue')])
                load.append(training[train_index][self.featuresindex.get('demandforecastvalue')])
                train_index += 1
            if len(price) < 96:
                if len(price) == 0:
                    iteration = test_index - 96
                while 0 <= iteration < test_index:
                    price.append(test[iteration][self.featuresindex.get('priceforecastvalue')])
                    load.append(test[iteration][self.featuresindex.get('demandforecastvalue')])
                    iteration += 1

            if len(price) == 96 and len(load) == 96:
                test[test_index][self.featuresindex.get('priceforecast')] = price
                test[test_index][self.featuresindex.get('demandforecast')] = load
            else:
                test[test_index][self.featuresindex.get('priceforecast')] = []
                test[test_index][self.featuresindex.get('demandforecast')] = []

        return np.array(test)

    def test_forecast(self, load_forecast, price_forecast, start=0, end=500):
        preProcessedData = self.preprocessing_data(self.config['DATA_FILE'], load_forecast, price_forecast)
        training_data, testingData = self.split_date(preProcessedData)
        testingData = self.create_prediction_dataset(training_data, testingData)
       
        obs = self.env.reset()

        cumm_rewards = 0.0
        baseline_reward = 0.0
        cumm_cost = 0.0
        cumm_cost_withoutbattery = 0.0

        explanation_data = []
        print(obs)
        obs = obs[0]
        old_soc = 40.0 #obs["soc"][0]
        for i in range(start, end):
            print(f"testing {i}")
            if len(np.array(testingData[i][self.featuresindex.get('priceforecast')])) == 96 and len(np.array(testingData[i+1][self.featuresindex.get('priceforecast')])) == 96:
                current_price = testingData[i][self.featuresindex.get('pricekWh')]
                obs, net_demand = self.forecast_find_state(i, testingData, old_soc, obs, price_forecast, load_forecast)
                actionPrediction, _states = self.model.predict(obs)
    
                if self.config["rl_algorithm"] in self.config["box_action_rl"]:
                    actionPrediction = actionPrediction[0]
                else:
                    actionPrediction = actionPrediction.min()

                print(self.env.step(actionPrediction))
                obs, rewards, terminated, done, info = self.env.step(actionPrediction)
                new_soc = info["soc"]
                next_obs, next_demand = self.forecast_find_state(i + 1, testingData, new_soc, obs, price_forecast,
                                                                 load_forecast)
                rewards, eff_cost = self.calculate_reward(info["actionTaken"], current_price, net_demand,
                                                          testingData[i][self.featuresindex.get('pv15m')],
                                                          testingData[i][self.featuresindex.get('publicgrid15m')],
                                                          new_soc, old_soc)
    
                cumm_rewards += rewards
                cumm_cost_withoutbattery += self.calculate_baseline_reward(current_price, net_demand)
    
                cumm_cost += cumm_rewards * (-1.0)
                baseline_reward += -cumm_cost_withoutbattery
                explanation_data.append(
                    self.create_explanations_data(net_demand, info['actionTaken'], current_price, new_soc, old_soc,
                                                  cumm_rewards,
                                                  baseline_reward, testingData[i], cumm_cost, cumm_cost_withoutbattery, eff_cost,
                                                 testingData[i][self.featuresindex.get('battery')],
                                                 testingData[i][self.featuresindex.get('pv15m')],
                                                 testingData[i][self.featuresindex.get('publicgrid15m')]))
    
                self.store_testing_data(net_demand, info['actionTaken'], cumm_rewards, next_demand, current_price, old_soc,
                                        new_soc,
                                        testingData[i][self.featuresindex.get('pricekWh')], baseline_reward, cumm_cost,
                                        cumm_cost_withoutbattery)
    
                # if i % 96 == 0 and i > 0:
                #     cumm_rewards = 0.0
                #     baseline_reward = 0.0
                #     cumm_cost = 0.0
                #     cumm_cost_withoutbattery = 0.0
    
                old_soc = new_soc
        self.model.save(self.config["saved_model_name"])

        return explanation_data
