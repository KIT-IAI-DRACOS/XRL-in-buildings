import json
import random
import gymnasium as gym
import pandas as pd
from gymnasium import spaces
import math
import numpy as np


class BasicEnv(gym.Env):
    metadata = {'render.modes': ['console']}

    def __init__(self):
        super(BasicEnv, self).__init__()
        self.__max_battery_level = 1.0
        # self.data = data
        self.action_space = spaces.Discrete(21)
        # self.action_space = spaces.Box(low=0, high=21, shape=(1,), dtype=np.fl)
        # self.observation_space = spaces.Dict({
        #     "0": spaces.Box(low=-100.0, high=100.0, shape=(1,), dtype=np.float32),
        #     "1": spaces.Box(low=-100.0, high=100.0,  shape=(1,), dtype=np.float32),
        #     "2": spaces.Box(low=-1.0, high=1.0,  shape=(1,), dtype=np.float32)
        # })
        self.observation_space = spaces.Box(low=-100.0, high=100.0, shape=(3,),
                                            dtype=np.float32)  # Dict({'netdemand': Discrete(2), 'batterlevel':Discrete(2)}) #

        # self.observation_space = spaces.Box(3)  # Dict({'netdemand': Discrete(2), 'batterlevel':Discrete(2)}) #
        self.actions_dictionary = {0: 0.0, 1: 0.1, 2: 0.20, 3: 0.30, 4: 0.40, 5: 0.50, 6: 0.60, 7: 0.70, 8: 0.80,
                                   9: 0.90, 10: 1.00, 11: -0.10, 12: -0.20, 13: -0.30, 14: -0.40,
                                   15: -0.50, 16: -0.60, 17: -0.70, 18: -0.80, 19: -0.90, 20: -1.00}
        self.time_dictionary = {}
        # self.rewards_dictionary = {0: 0, 1: -10.0, 2: 10.0}
        self.__battery_level = 1.0
        self.__charge_efficiency = 0.7
        self.__discharge_efficiency = 0.34
        self.__max_charging_rate = 0.9
        self.__max_discharging_rate = 0.42
        self.current_battery_level = 0.0
        self.soc = 1.0
        self.demand = random.uniform(-20.0, 20.0)

    def calculate_reward(self, new_soc, old_soc):
        change = new_soc - old_soc
        bes = (change * config["battery"]["capacity"] * config["battery"]["voltage"])
        effective_demand = 11.45 + bes

        if effective_demand < 0:
            multiplier = -0.5
        else:
            multiplier = -1.0
        # if action >= 0.0:
        #     multiplier = 1.0

        return 0.23 * effective_demand * multiplier

    # overriding the method step of Environment
    def step(self, action):

        # reward = self.actions_dictionary.get(action)

        done = False
        old_soc = self.current_battery_level
        # print("Action taken", action)
        actionTaken = self.actions_dictionary.get(action)
        new_battery_level, actualAction = self.finding_new_battery_level(action=actionTaken,
                                                                         existing_level=self.current_battery_level)
        reward = self.calculate_reward(new_battery_level, self.current_battery_level)
        self.current_battery_level = new_battery_level
        # print(f'Self current battery {self.current_battery_level}')
        info = {}

        # return dict({
        #     "0": np.array([11.23], dtype=float),
        #     "1": np.array([0.23], dtype=float),
        #     "2": np.array([old_soc], dtype=float)
        # }),  reward, actionTaken, done, info
        self.soc = random.uniform(0.0, 1.0)
        self.demand = random.uniform(-20.0, 20.0)
        return np.asarray([self.demand, self.soc, self.current_battery_level]),  reward, actionTaken, done, info
        # return new_battery_level, reward, actionTaken, done, info

    # method for dynamically finding out the battery level after taking the action
    def finding_new_battery_level(self, action, existing_level):
        # action_state = self.actions_dictionary.get(action)
        actualAction = action
        if action == 0.0:
            # print(f"no change {existing_level} after action {action_state}")
            return existing_level, action
        if action < 0.0:
            # return (1 // self.__charge_efficiency) * np.minimum(self.__max_charging_rate,
            #                                                     self.__max_battery_level - existing_level)
            next_soc = min((existing_level + abs(action)),
                           self.__max_battery_level)
            if (existing_level + abs(action)) > self.__max_battery_level:
                actualAction = self.__max_battery_level - existing_level
            # print(f"change after {(1 // self.__charge_efficiency) * charging_rate} after action {action_state}")
            # return (1 // self.__charge_efficiency) * charging_rate
            return next_soc, actualAction
        if action > 0.0:
            next_soc = max((existing_level - action), 0.0)
            # print(f"change after {self.__discharge_efficiency * discharging_rate} after action {action_state}")
            # return self.__discharge_efficiency * discharging_rate
            if existing_level - action < 0.0:
                actualAction = existing_level
            return next_soc, actualAction
            # return self.__discharge_efficiency * np.minimum(self.__max_discharging_rate, existing_level)

    # method to find the state based on current battery level, demand and generation
    def find_state(self, index, data, battery_level):
        # net demand = demand - generation
        net_demand = -data[index][6] + data[index][1]

        # battery energy level
        level = battery_level

        # print(f'Net Demand: {net_demand}, Battery Level: {level}')

        state = -1

        if ~np.isnan(net_demand):
            if net_demand > 0.0 and level < self.__max_battery_level:
                state = 0
            if net_demand <= 0.0 and level < self.__max_battery_level:
                state = 1
            if net_demand > 0.0 and level == self.__max_battery_level:
                state = 2
            if net_demand <= 0.0 and level == self.__max_battery_level:
                state = 3

        return state

    def reset(self, seed=None):

        return (np.asarray([self.demand, self.soc, self.current_battery_level]),{})

    def render(self, mode='console'):
        pass

    def close(self):
        pass


with open('configurations.json') as f:
    config = json.load(f)

file= config['DATA_FILE']
featuresindex=config['MODEL_FEATURES']

def reading_file(path):
    mydata = pd.read_csv(path)
    return mydata


def preprocessing_data(fileName):
    mydata = reading_file(fileName)
    mydata = mydata.fillna(0)
    # mydata['publicgrid15m']=mydata['publicgrid15m'].abs()
    # mydata['appliancesdemand15m']=mydata['appliancesdemand15m'].abs()
    # mydata['pv15m']=mydata['pv15m'].abs()
    # mydata['heatpump']=mydata['heatpump'].abs()
    # mydata['chargingstation15m']=mydata['chargingstation15m'].abs()
    # mydata['kitchen15m']=mydata['kitchen15m'].abs()
    # mydata['wallbox15m']=mydata['wallbox15m'].abs()
    return mydata

def split_date(data):
    lenData = len(data)
    trainingDataRatio = int(lenData * 0.8)
    return np.array(data[0:trainingDataRatio]), np.array(data[trainingDataRatio + 1: lenData - 1])

class HouseEnv(gym.Env):
    metadata = {'render.modes': ['console']}

    def __init__(self):
        super(HouseEnv, self).__init__()
        self.__max_battery_level = 1.0
        # self.data = data
        self.data=preprocessing_data(file)
        self.data, testingData = split_date(self.data)
        self.action_space = spaces.Discrete(7)
        self.observation_space = spaces.Box(low=-10000.0, high=10000.0, shape=(17,),
                                            dtype=np.float64)  # Dict({'netdemand': Discrete(2), 'batterlevel':Discrete(2)}) #

        self.actions_dictionary = {0: 0.0, 1: 0.5, 2: 0.10, 3: 0.15, 4: -0.5, 5: -0.10, 6: -0.15}
        self.index=0
        self.__battery_level = 1.0
        self.__charge_efficiency = 0.7
        self.__discharge_efficiency = 0.34
        self.__max_charging_rate = 0.9
        self.__max_discharging_rate = 0.42
        self.current_battery_level = 1.0
        self.soc = 1.0
        self.demand = random.uniform(-20.0, 20.0)
        self.misc = random.uniform(-20.0, 20.0)
        self.pvbattery = random.uniform(-20.0, 20.0)
        self.heatpump = random.uniform(-20.0, 20.0)
        self.chargingstation = random.uniform(-20.0, 20.0)
        self.kitchen = random.uniform(-20.0, 20.0)
        self.wallbox = random.uniform(-20.0, 20.0)
        self.price = random.uniform(-5.0, 20.0)
        self.temp=random.uniform(-9.0, 30.0)
        self.day=random.randint(1,31)
        self.month=random.randint(1,12)
        self.hour=random.randint(0, 23)
        self.isholiday=random.randint(0,1)
        self.humidity=random.uniform(10.0,100.0)
        self.pressure=random.uniform(950.0,1025.0)
        self.rainfall=random.uniform(0.0,30.0)
        self.windspeed=random.uniform(0.0,20.0)





    def calculate_reward(self, new_soc, old_soc):
        if new_soc-self.soc == 0.0:
            return -0.05 #small penalty
        battery_power = current * 50.0
        effective_demand = self.pv - battery_power - self.demand

        if effective_demand < 0:
            multiplier = -1.0
        else:
            multiplier = -0.5

        if self.grid < 0:
            grid_multiplier = -1.0
        else:
            grid_multiplier = -0.5 

        effective_cost = self.price * effective_demand * multiplier

        cost = self.grid * self.price * grid_multiplier

        weighted_reward = 0.1 * cost - 0.1 * effective_cost
        return weighted_reward

    # overriding the method step of Environment
    def step(self, action):


        done = False
        old_soc = self.current_battery_level
        actionTaken = self.actions_dictionary.get(action)
        new_battery_level, actualAction = self.finding_new_battery_level(action=actionTaken,
                                                                         existing_level=self.current_battery_level)
        reward = self.calculate_reward(new_battery_level, self.current_battery_level)
        self.current_battery_level = new_battery_level
        info = {'actionTaken': actionTaken}

        self.soc = new_battery_level
        return np.asarray([self.misc, self.pvbattery, self.heatpump, self.chargingstation, self.kitchen, self.wallbox, self.price, self.soc, self.temp,
                           self.day, self.month, self.hour, self.isholiday, self.humidity, self.pressure, self.rainfall, self.windspeed]), reward, False, done, info

    # method for dynamically finding out the battery level after taking the action
    def finding_new_battery_level(self, action, existing_level):
        actualAction = action
        #idle
        if action == 0.0:
            return existing_level, action
        #charge
        if action < 0.0:
            next_soc = min((existing_level + abs(action)),
                           self.__max_battery_level)
            if (existing_level + abs(action)) > self.__max_battery_level:
                actualAction = self.__max_battery_level - existing_level
            return next_soc, actualAction
        #utilize the battery
        if action > 0.0:
            next_soc = max((existing_level - action, 0.0))
            if existing_level - action < 0.0:
                actualAction = existing_level
            return next_soc, actualAction

    def reset(self, seed=None, options=None):
        self.soc = 1.0
        df = pd.DataFrame(self.data)
        self.demand = (df[featuresindex.get('publicgrid')][self.index] - df[featuresindex.get('publicgrid')].min()) / (
                    df[featuresindex.get('publicgrid')].max() - df[featuresindex.get('publicgrid')].min())
        self.misc = (df[featuresindex.get('appliancesdemand15m')][self.index] - df[
            featuresindex.get('appliancesdemand15m')].min()) / (df[featuresindex.get('appliancesdemand15m')].max() - df[
            featuresindex.get('appliancesdemand15m')].min())
        self.pvbattery = (df[featuresindex.get('pv15m')][self.index] - df[featuresindex.get('pv15m')].min()) / (
                    df[featuresindex.get('pv15m')].max() - df[featuresindex.get('pv15m')].min())
        self.heatpump = (df[featuresindex.get('heatpump')][self.index] - df[featuresindex.get('heatpump')].min()) / (
                    df[featuresindex.get('heatpump')].max() - df[featuresindex.get('heatpump')].min())
        self.chargingstation = (df[featuresindex.get('chargingstation15m')][self.index] - df[
            featuresindex.get('chargingstation15m')].min()) / (df[featuresindex.get('chargingstation15m')].max() - df[
            featuresindex.get('chargingstation15m')].min())
        self.kitchen = (df[featuresindex.get('kitchen15m')][self.index] - df[featuresindex.get('kitchen15m')].min()) / (
                    df[featuresindex.get('kitchen15m')].max() - df[featuresindex.get('kitchen15m')].min())
        self.wallbox = (df[featuresindex.get('wallbox15m')][self.index] - df[featuresindex.get('wallbox15m')].min()) / (
                    df[featuresindex.get('wallbox15m')].max() - df[featuresindex.get('wallbox15m')].min())
        self.price = (df[featuresindex.get('pricekWh')][self.index] - df[featuresindex.get('pricekWh')].min()) / (
                    df[featuresindex.get('pricekWh')].max() - df[featuresindex.get('pricekWh')].min())
        self.temp = (df[featuresindex.get('temperature')][self.index] - df[featuresindex.get('temperature')].min()) / (
                    df[featuresindex.get('temperature')].max() - df[featuresindex.get('temperature')].min())
        self.day = self.data[self.index][featuresindex.get('day')]
        self.month = self.data[self.index][featuresindex.get('month')]
        self.hour = self.data[self.index][featuresindex.get('hour')]
        self.isholiday = self.data[self.index][featuresindex.get('isholiday')]
        self.humidity = (df[featuresindex.get('humidity15m')][self.index] - df[
            featuresindex.get('humidity15m')].min()) / (df[featuresindex.get('humidity15m')].max() - df[
            featuresindex.get('humidity15m')].min())
        self.pressure = (df[featuresindex.get('pressure15m')][self.index] - df[
            featuresindex.get('pressure15m')].min()) / (df[featuresindex.get('pressure15m')].max() - df[
            featuresindex.get('pressure15m')].min())
        self.rainfall = (df[featuresindex.get('rainfall15m')][self.index] - df[
            featuresindex.get('rainfall15m')].min()) / (df[featuresindex.get('rainfall15m')].max() - df[
            featuresindex.get('rainfall15m')].min())
        self.windspeed = (df[featuresindex.get('windspeed15m')][self.index] - df[
            featuresindex.get('windspeed15m')].min()) / (df[featuresindex.get('windspeed15m')].max() - df[
            featuresindex.get('windspeed15m')].min())
        # self.index=self.index+1
        self.current_battery_level=1.0
        return (np.asarray(
            [self.misc, self.pvbattery, self.heatpump, self.chargingstation, self.kitchen, self.wallbox, self.price,
             self.soc, self.temp,
             self.day, self.month, self.hour, self.isholiday, self.humidity, self.pressure, self.rainfall,
             self.windspeed]), {})
    def render(self, mode='console'):
        pass

    def close(self):
        pass

class HouseEnvBoxAction(gym.Env):
    metadata = {'render.modes': ['console']}

    def __init__(self):
        super(HouseEnvBoxAction, self).__init__()
        self.__max_battery_level = 100.0
        self.__min_battery_level = 0.0
        self.coeff = 0.09
        self.data=preprocessing_data(file)
        self.data, testingData = split_date(self.data)
        self.action_space = spaces.Box(low=-60.0, high=60.0, shape=(1,),
                                            dtype=np.float32)

        self.observation_space = spaces.Box(low=-10000.0, high=10000.0, shape=(13,),
                                            dtype=np.float64)  # Dict({'netdemand': Discrete(2), 'batterlevel':Discrete(2)}) #

        self.actions_dictionary = {0: -60.0, 1: -50.0, 2: -40.0, 3: -30.0, 4: -20.0, 5: -10.0,
                                   6: 0.0,
                                   7: 10.0, 8: 20.0, 9: 30.0, 10: 40.0, 11: 50.0, 12: 60.0}
        self.index = 0
        self.__battery_level = 1.0
        self.__charge_efficiency = 0.09
        self.__discharge_efficiency = 0.09
        self.current_battery_level = 100.0
        self.soc = 100.0
        self.grid = random.uniform(-20.0, 20.0)
        self.demand = random.uniform(-20.0, 20.0)
        self.pv = random.uniform(-20.0, 20.0)
        self.battery = random.uniform(-20.0, 20.0)
        self.price = random.uniform(-5.0, 20.0)
        self.temp = random.uniform(-9.0, 30.0)
        self.day = random.randint(1, 31)
        self.month = random.randint(1, 12)
        self.hour = random.randint(0, 23)
        self.isholiday = random.randint(0, 1)
        self.humidity = random.uniform(10.0, 100.0)
        self.pressure = random.uniform(950.0, 1025.0)
        self.rainfall = random.uniform(0.0, 30.0)
        self.windspeed = random.uniform(0.0, 20.0)

    def calculate_reward(self, current, new_soc):
        if new_soc-self.soc == 0.0:
            return -0.05
        battery_power = current * 50.0
        # bes = (change * config["battery"]["capacity"] * config["battery"]["voltage"])
        effective_demand = self.pv - battery_power - self.demand

        if effective_demand < 0:
            multiplier = -1.0
        else:
            multiplier = -0.5

        if self.grid < 0:
            grid_multiplier = -1.0
        else:
            grid_multiplier = -0.5

        effective_cost = self.price * effective_demand * multiplier

        cost = self.grid * self.price * grid_multiplier

        weighted_reward = 0.1 * cost - 0.1 * effective_cost
        return weighted_reward

    # overriding the method step of Environment
    def step(self, action):


        done = False
        actionTaken = int(action[0])
        # actionTaken = self.actions_dictionary.get(actionTaken)
        new_battery_level = self.finding_new_battery_level(action=actionTaken,
                                                           existing_level=self.soc)

        reward = self.calculate_reward(actionTaken, new_battery_level)
        self.current_battery_level = new_battery_level
        info = {'actionTaken': actionTaken}

        self.soc = new_battery_level
        return np.asarray([self.pv, self.battery, self.price, self.temp, self.soc,
                           self.day, self.month, self.hour, self.isholiday, self.humidity, self.pressure, self.rainfall,
                           self.windspeed]), reward, False, done, info

        # method for dynamically finding out the battery level after taking the action

    def finding_new_battery_level(self, action, existing_level):
        if action > 0:
            next_soc = min(existing_level + self.coeff * action, self.__max_battery_level)
        else:
            next_soc = max(existing_level + self.coeff * action, self.__min_battery_level)

        return next_soc

    def reset(self, seed=None, options=None):
        self.soc = random.uniform(0.0, 100.0)
        df = pd.DataFrame(self.data)
        self.current_battery_level = random.uniform(0.0, 1000.0)
        self.grid = random.uniform(-20.0, 20.0)
        self.demand = random.uniform(-20.0, 20.0)
        self.pv = random.uniform(-20.0, 20.0)
        self.battery = random.uniform(-20.0, 20.0)
        self.price = random.uniform(-5.0, 20.0)
        self.temp = random.uniform(-9.0, 30.0)
        self.day = random.randint(1, 31)
        self.month = random.randint(1, 12)
        self.hour = random.randint(0, 23)
        self.isholiday = random.randint(0, 1)
        self.humidity = random.uniform(10.0, 100.0)
        self.pressure = random.uniform(950.0, 1025.0)
        self.rainfall = random.uniform(0.0, 30.0)
        self.windspeed = random.uniform(0.0, 20.0)
        return (np.asarray(
            [self.pv, self.battery, self.price, self.temp, self.soc,
             self.day, self.month, self.hour, self.isholiday, self.humidity, self.pressure, self.rainfall,
             self.windspeed]), {})

    def render(self, mode='console'):
        pass

    def close(self):
        pass


class ForecastHouseEnv(gym.Env):
    metadata = {'render.modes': ['console']}

    def __init__(self):
        super(ForecastHouseEnv, self).__init__()
        self.__max_battery_level = 100.0
        self.__min_battery_level = 0.0
        self.coeff = 0.09
        self.forecast = [random.uniform(-20.0, 1000.0), random.uniform(-20.0, 1000.0), random.uniform(-20.0, 1000.0), random.uniform(-20.0, 1000.0)]
        # self.day, self.month, self.hour, self.isholiday, self.humidity, self.pressure, self.rainfall,
        # self.windspeed]
        self.observation_space = spaces.Dict({
            "pv": gym.spaces.Box(low=-1000.0, high=1000.0, shape=(1,), dtype=np.float32),
            "demand": gym.spaces.Box(low=-20.0, high=1000.0, shape=(1,), dtype=np.float32),
            "battery": gym.spaces.Box(low=-1000.0, high=1000.0, shape=(1,), dtype=np.float32),
            "price": gym.spaces.Box(low=-1.0, high=20.0, shape=(1,), dtype=np.float32),
            "temp": gym.spaces.Box(low=-20.0, high=50.0, shape=(1,), dtype=np.float32),
            "soc": gym.spaces.Box(low=0.0, high=100.0, shape=(1,), dtype=np.float32),
            "day": gym.spaces.Box(low=1, high=31, shape=(1,), dtype=int),
            "month": gym.spaces.Box(low=1, high=12, shape=(1,), dtype=int),
            "hour": gym.spaces.Box(low=0, high=23, shape=(1,), dtype=int),
            "isholiday": gym.spaces.Box(low=0, high=1, shape=(1,), dtype=int),
            # "humidity": gym.spaces.Box(low=-0.0, high=100.0, shape=(1,), dtype=np.float32),
            "pressure": gym.spaces.Box(low=950.0, high=1025.0, shape=(1,), dtype=np.float32),
            "rainfall": gym.spaces.Box(low=0.0, high=30.0, shape=(1,), dtype=np.float32),
            "windspeed": gym.spaces.Box(low=0.0, high=20.0, shape=(1,), dtype=np.float32),
            "demandforecast": gym.spaces.Box(low=-20.0, high=1000.0, shape=(4,), dtype=np.float32),
            "priceforecast": gym.spaces.Box(low=-1.0, high=20.0, shape=(4,), dtype=np.float32)
        })

        self.action_space = spaces.Discrete(13)

        self.actions_dictionary = {0: -60.0, 1: -50.0, 2: -40.0, 3: -30.0, 4: -20.0, 5: -10.0,
                                   6: 0.0,
                                   7: 10.0, 8: 20.0, 9: 30.0, 10: 40.0, 11: 50.0, 12: 60.0}
        self.__battery_level = 1.0
        self.__charge_efficiency = 0.09
        self.__discharge_efficiency = 0.09
        self.current_battery_level = 100.0
        self.grid = random.uniform(-1000.0, 1000.0)
        self.demand = random.uniform(-1000.0, 1000.0)
        self.soc = random.uniform(0.0, 100.0)
        self.current_battery_level = random.uniform(0.0, 1000.0)
        self.demand = random.uniform(-20.0, 1000.0)
        self.pv = random.uniform(-1000.0, 1000.0)
        self.battery = random.uniform(-1000.0, 1000.0)
        self.price = random.uniform(-5.0, 20.0)
        self.temp = random.uniform(-9.0, 50.0)
        self.day = random.randint(1, 31)
        self.month = random.randint(1, 12)
        self.hour = random.randint(0, 23)
        self.isholiday = random.randint(0, 1)
        self.humidity = random.uniform(0.0, 100.0)
        self.pressure = random.uniform(950.0, 1025.0)
        self.rainfall = random.uniform(0.0, 30.0)
        self.windspeed = random.uniform(0.0, 20.0)


    def calculate_reward(self, current, new_soc):
        if new_soc-self.soc == 0.0:
            return -0.05
        battery_power = current * 50.0
        # bes = (change * config["battery"]["capacity"] * config["battery"]["voltage"])
        effective_demand = self.pv - battery_power - self.demand

        if effective_demand < 0:
            multiplier = -1.0
        else:
            multiplier = -0.5

        if self.grid < 0:
            grid_multiplier = -1.0
        else:
            grid_multiplier = -0.5 

        effective_cost = self.price * effective_demand * multiplier

        cost = self.grid * self.price * grid_multiplier

        weighted_reward = 0.1 * cost - 0.1 * effective_cost
        return weighted_reward

        # overriding the method step of Environment


    def step(self, action):
        done = False
        actionTaken = self.actions_dictionary.get(action)
        new_battery_level = self.finding_new_battery_level(action=actionTaken,
                                                           existing_level=self.soc)
        reward = self.calculate_reward(actionTaken, new_battery_level)
        self.current_battery_level = new_battery_level
        info = {'actionTaken': actionTaken, 'soc':self.soc}
        truncated = False

        self.soc = new_battery_level

        current_state = self.observation_space.sample()
        current_state["pv"] = np.array([self.pv], dtype=np.float32)
        current_state["demand"] = np.array([self.demand], dtype=np.float32)
        current_state["battery"] = np.array([self.battery], dtype=np.float32)
        current_state["price"] = np.array([self.price], dtype=np.float32)
        current_state["temp"] = np.array([self.temp], dtype=np.float32)
        current_state["soc"] = np.array([self.soc], dtype=np.float32)
        current_state["day"] = np.array([self.day], dtype=int)
        current_state["month"] = np.array([self.month], dtype=int)
        current_state["hour"] = np.array([self.hour], dtype=int)
        current_state["isholiday"] = np.array([self.isholiday], dtype=int)
        # current_state["humidity"] = np.array([self.humidity], dtype=np.float32)
        current_state["pressure"] = np.array([self.pressure], dtype=np.float32)
        current_state["rainfall"] = np.array([self.rainfall], dtype=np.float32)
        current_state["windspeed"] = np.array([self.windspeed], dtype=np.float32)
        current_state['demandforecast'] = np.array([random.uniform(-20.0, 1000.0), random.uniform(-20.0, 1000.0),
                                                    random.uniform(-20.0, 1000.0), random.uniform(-20.0, 1000.0)],
                                                   dtype=np.float32)
        current_state['priceforecast'] = np.array([random.uniform(-1.0, 20.0), random.uniform(-1.0, 20.0),
                                                    random.uniform(-1.0, 20.0), random.uniform(-1.0, 20.0)],
                                                   dtype=np.float32)
        return current_state, reward, truncated, done, info

        
    # method for dynamically finding out the battery level after taking the action
    def finding_new_battery_level(self, action, existing_level):
        if action > 0:
            next_soc = min(existing_level + self.coeff * action, self.__max_battery_level)
        else:
            next_soc = max(existing_level + self.coeff * action, self.__min_battery_level)

        return next_soc


    def reset(self, seed=None, options=None):
        current_state = self.observation_space.sample()
        self.soc = random.uniform(0.0, 100.0)
        self.current_battery_level = random.uniform(0.0, 1000.0)
        self.demand = random.uniform(-20.0, 1000.0)
        self.pv = random.uniform(-1000.0, 1000.0)
        self.battery = random.uniform(-1000.0, 1000.0)
        self.price = random.uniform(-1.0, 20.0)
        self.temp = random.uniform(-9.0, 50.0)
        self.day = random.randint(1, 31)
        self.month = random.randint(1, 12)
        self.hour = random.randint(0, 23)
        self.isholiday = random.randint(0, 1)
        self.humidity = random.uniform(0.0, 100.0)
        self.pressure = random.uniform(950.0, 1025.0)
        self.rainfall = random.uniform(0.0, 30.0)
        self.windspeed = random.uniform(0.0, 20.0)
        current_state["pv"]=np.array([self.pv], dtype=np.float32)
        current_state["demand"] = np.array([self.demand], dtype=np.float32)
        current_state["battery"]=np.array([self.battery], dtype=np.float32)
        current_state["price"]=np.array([self.price], dtype=np.float32)
        current_state["temp"]=np.array([self.temp], dtype=np.float32)
        current_state["soc"]=np.array([self.soc], dtype=np.float32)
        current_state["day"]=np.array([self.day], dtype=int)
        current_state["month"]=np.array([self.month], dtype=int)
        current_state["hour"]=np.array([self.hour], dtype=int)
        current_state["isholiday"]=np.array([self.isholiday], dtype=int)
        # current_state["humidity"]=np.array([self.humidity], dtype=np.float32)
        current_state["pressure"]=np.array([self.pressure], dtype=np.float32)
        current_state["rainfall"]=np.array([self.rainfall], dtype=np.float32)
        current_state["windspeed"]=np.array([self.windspeed], dtype=np.float32)
        current_state['demandforecast'] = np.array([random.uniform(-20.0, 1000.0), random.uniform(-20.0, 1000.0),
                                                    random.uniform(-20.0, 1000.0), random.uniform(-20.0, 1000.0)], dtype=np.float32)
        current_state['priceforecast'] = np.array([random.uniform(-1.0, 20.0), random.uniform(-1.0, 20.0),
                                                   random.uniform(-1.0, 20.0), random.uniform(-1.0, 20.0)],
                                                  dtype=np.float32)

        return (current_state, {})


    def render(self, mode='console'):
        pass

    def close(self):
        pass

class HouseEnvironmentWithBattery(gym.Env):
    metadata = {'render.modes': ['console']}

    def __init__(self):
        super(HouseEnvironmentWithBattery, self).__init__()
        self.__max_battery_level = 100.0
        self.__min_battery_level = 0.0
        self.coeff= 0.09
        self.data=preprocessing_data(file)
        self.data, testingData = split_date(self.data)
        self.action_space = spaces.Discrete(13)
        self.observation_space = spaces.Box(low=-10000.0, high=10000.0, shape=(13,),
                                            dtype=np.float64)  # Dict({'netdemand': Discrete(2), 'batterlevel':Discrete(2)}) #

        self.actions_dictionary = {0: -60.0, 1: -50.0, 2: -40.0, 3: -30.0, 4: -20.0, 5: -10.0,
                                   6: 0.0,
                                   7: 10.0, 8: 20.0, 9: 30.0, 10: 40.0, 11: 50.0, 12: 60.0}
        self.index=0
        self.__battery_level = 1.0
        self.__charge_efficiency = 0.09
        self.__discharge_efficiency = 0.09
        self.current_battery_level = 100.0
        self.soc = 100.0
        self.grid = random.uniform(-20.0, 20.0)
        self.demand = random.uniform(-20.0, 20.0)
        self.pv = random.uniform(-20.0, 20.0)
        self.battery = random.uniform(-20.0, 20.0)
        self.price = random.uniform(-5.0, 20.0)
        self.temp=random.uniform(-9.0, 30.0)
        self.day=random.randint(1,31)
        self.month=random.randint(1,12)
        self.hour=random.randint(0, 23)
        self.isholiday=random.randint(0,1)
        self.humidity=random.uniform(10.0,100.0)
        self.pressure=random.uniform(950.0,1025.0)
        self.rainfall=random.uniform(0.0,30.0)
        self.windspeed=random.uniform(0.0,20.0)

    def calculate_reward(self, current, new_soc):
        if new_soc-self.soc == 0.0:
            return -0.05
        battery_power = current * 50.0
        effective_demand = self.pv - battery_power - self.demand

        if effective_demand < 0:
            multiplier = -1.0
        else:
            multiplier = -0.5

        if self.grid < 0:
            grid_multiplier = -1.0
        else:
            grid_multiplier = -0.5

        effective_cost = self.price * effective_demand * multiplier

        cost = self.grid * self.price * grid_multiplier

        weighted_reward = 0.1 * cost - 0.1 * effective_cost
        return weighted_reward

    # overriding the method step of Environment
    def step(self, action):


        done = False
        old_soc = self.soc
        actionTaken = self.actions_dictionary.get(action)
        new_battery_level = self.finding_new_battery_level(action=actionTaken,
                                                                         existing_level=self.soc)

        reward = self.calculate_reward(actionTaken, new_battery_level)
        self.current_battery_level = new_battery_level
        info = {'actionTaken': actionTaken}

        self.soc = new_battery_level
        return np.asarray([self.pv, self.battery, self.price, self.temp, self.soc,
             self.day, self.month, self.hour, self.isholiday, self.humidity, self.pressure, self.rainfall,
             self.windspeed]), reward, False, done, info

    # method for dynamically finding out the battery level after taking the action
    def finding_new_battery_level(self, action, existing_level):
        if action > 0:
            next_soc = min(existing_level + self.coeff * action, self.__max_battery_level)
        else:
            next_soc = max(existing_level + self.coeff * action, self.__min_battery_level)

        return next_soc

    def reset(self, seed=None, options=None):
        self.soc = random.uniform(0.0, 100.0)
        df = pd.DataFrame(self.data)
        
        self.current_battery_level=random.uniform(0.0, 1000.0)
        self.grid = random.uniform(-20.0, 20.0)
        self.demand = random.uniform(-20.0, 20.0)
        self.pv = random.uniform(-20.0, 20.0)
        self.battery = random.uniform(-20.0, 20.0)
        self.price = random.uniform(-5.0, 20.0)
        self.temp = random.uniform(-9.0, 30.0)
        self.day = random.randint(1, 31)
        self.month = random.randint(1, 12)
        self.hour = random.randint(0, 23)
        self.isholiday = random.randint(0, 1)
        self.humidity = random.uniform(10.0, 100.0)
        self.pressure = random.uniform(950.0, 1025.0)
        self.rainfall = random.uniform(0.0, 30.0)
        self.windspeed = random.uniform(0.0, 20.0)
        return (np.asarray(
            [self.pv, self.battery, self.price, self.temp, self.soc,
             self.day, self.month, self.hour, self.isholiday, self.humidity, self.pressure, self.rainfall,
             self.windspeed]), {})
    def render(self, mode='console'):
        pass

    def close(self):
        pass

class ForecastHouseBoxActionEnv(gym.Env):
    metadata = {'render.modes': ['console']}

    def __init__(self):
        super(ForecastHouseBoxActionEnv, self).__init__()
        self.__max_battery_level = 100.0
        self.__min_battery_level = 0.0
        self.coeff = 0.09
        self.forecast = [random.uniform(-20.0, 1000.0), random.uniform(-20.0, 1000.0), random.uniform(-20.0, 1000.0), random.uniform(-20.0, 1000.0)]
        # self.day, self.month, self.hour, self.isholiday, self.humidity, self.pressure, self.rainfall,
        # self.windspeed]
        self.observation_space = spaces.Dict({
            "pv": gym.spaces.Box(low=-1000.0, high=1000.0, shape=(1,), dtype=np.float32),
            "demand": gym.spaces.Box(low=-20.0, high=1000.0, shape=(1,), dtype=np.float32),
            "battery": gym.spaces.Box(low=-1000.0, high=1000.0, shape=(1,), dtype=np.float32),
            "price": gym.spaces.Box(low=-20.0, high=20.0, shape=(1,), dtype=np.float32),
            "temp": gym.spaces.Box(low=-20.0, high=50.0, shape=(1,), dtype=np.float32),
            "soc": gym.spaces.Box(low=0.0, high=100.0, shape=(1,), dtype=np.float32),
            "day": gym.spaces.Box(low=1, high=31, shape=(1,), dtype=int),
            "month": gym.spaces.Box(low=1, high=12, shape=(1,), dtype=int),
            "hour": gym.spaces.Box(low=0, high=23, shape=(1,), dtype=int),
            "isholiday": gym.spaces.Box(low=0, high=1, shape=(1,), dtype=int),
            # "humidity": gym.spaces.Box(low=-0.0, high=100.0, shape=(1,), dtype=np.float32),
            "pressure": gym.spaces.Box(low=950.0, high=1025.0, shape=(1,), dtype=np.float32),
            "rainfall": gym.spaces.Box(low=0.0, high=30.0, shape=(1,), dtype=np.float32),
            "windspeed": gym.spaces.Box(low=0.0, high=20.0, shape=(1,), dtype=np.float32),
            "demandforecast": gym.spaces.Box(low=-20.0, high=1000.0, shape=(4,), dtype=np.float32),
            "priceforecast": gym.spaces.Box(low=-20.0, high=20.0, shape=(4,), dtype=np.float32)
        })

        self.action_space = spaces.Box(low=-60.0, high=60.0, shape=(1,),
                                       dtype=np.float32)

        self.actions_dictionary = {0: -60.0, 1: -50.0, 2: -40.0, 3: -30.0, 4: -20.0, 5: -10.0,
                                   6: 0.0,
                                   7: 10.0, 8: 20.0, 9: 30.0, 10: 40.0, 11: 50.0, 12: 60.0}
        self.__battery_level = 1.0
        self.__charge_efficiency = 0.09
        self.__discharge_efficiency = 0.09
        self.current_battery_level = 100.0
        self.grid = random.uniform(-1000.0, 1000.0)
        self.demand = random.uniform(-1000.0, 1000.0)
        self.soc = random.uniform(0.0, 100.0)
        self.current_battery_level = random.uniform(0.0, 1000.0)
        self.demand = random.uniform(-20.0, 1000.0)
        self.pv = random.uniform(-1000.0, 1000.0)
        self.battery = random.uniform(-1000.0, 1000.0)
        self.price = random.uniform(-5.0, 20.0)
        self.temp = random.uniform(-9.0, 50.0)
        self.day = random.randint(1, 31)
        self.month = random.randint(1, 12)
        self.hour = random.randint(0, 23)
        self.isholiday = random.randint(0, 1)
        self.humidity = random.uniform(0.0, 100.0)
        self.pressure = random.uniform(950.0, 1025.0)
        self.rainfall = random.uniform(0.0, 30.0)
        self.windspeed = random.uniform(0.0, 20.0)


    def calculate_reward(self, current, new_soc):
        if new_soc-self.soc == 0.0:
            return -0.05
        battery_power = current * 50.0
        # bes = (change * config["battery"]["capacity"] * config["battery"]["voltage"])
        effective_demand = self.pv - battery_power - self.demand

        if effective_demand < 0:
            multiplier = -1.0
        else:
            multiplier = -0.5

        if self.grid < 0:
            grid_multiplier = -1.0
        else:
            grid_multiplier = -0.5 

        effective_cost = self.price * effective_demand * multiplier

        cost = self.grid * self.price * grid_multiplier

        weighted_reward = 0.1 * cost - 0.1 * effective_cost
        return weighted_reward

        # overriding the method step of Environment


    def step(self, action):
        done = False
        actionTaken = int(action[0])
        new_battery_level = self.finding_new_battery_level(action=actionTaken,
                                                           existing_level=self.soc)

        reward = self.calculate_reward(actionTaken, new_battery_level)
        self.current_battery_level = new_battery_level
        info = {'actionTaken': actionTaken, 'soc':self.soc}

        self.soc = new_battery_level

        current_state = self.observation_space.sample()
        current_state["pv"] = np.array([self.pv], dtype=np.float32)
        current_state["demand"] = np.array([self.demand], dtype=np.float32)
        current_state["battery"] = np.array([self.battery], dtype=np.float32)
        current_state["price"] = np.array([self.price], dtype=np.float32)
        current_state["temp"] = np.array([self.temp], dtype=np.float32)
        current_state["soc"] = np.array([self.soc], dtype=np.float32)
        current_state["day"] = np.array([self.day], dtype=int)
        current_state["month"] = np.array([self.month], dtype=int)
        current_state["hour"] = np.array([self.hour], dtype=int)
        current_state["isholiday"] = np.array([self.isholiday], dtype=int)
        # current_state["humidity"] = np.array([self.humidity], dtype=np.float32)
        current_state["pressure"] = np.array([self.pressure], dtype=np.float32)
        current_state["rainfall"] = np.array([self.rainfall], dtype=np.float32)
        current_state["windspeed"] = np.array([self.windspeed], dtype=np.float32)
        current_state['demandforecast'] = np.array([random.uniform(-20.0, 1000.0), random.uniform(-20.0, 1000.0),
                                                    random.uniform(-20.0, 1000.0), random.uniform(-20.0, 1000.0)],
                                                   dtype=np.float32)
        current_state['priceforecast'] = np.array([random.uniform(-20.0, 20.0), random.uniform(-20.0, 20.0),
                                                    random.uniform(-20.0, 20.0), random.uniform(-20.0, 20.0)],
                                                   dtype=np.float32)
        return current_state, reward, False, done, info

        # method for dynamically finding out the battery level after taking the action


    def finding_new_battery_level(self, action, existing_level):
        if action > 0:
            next_soc = min(existing_level + self.coeff * action, self.__max_battery_level)
        else:
            next_soc = max(existing_level + self.coeff * action, self.__min_battery_level)

        return next_soc


    def reset(self, seed=None, options=None):
        current_state = self.observation_space.sample()
        self.soc = random.uniform(0.0, 100.0)
        self.current_battery_level = random.uniform(0.0, 1000.0)
        self.demand = random.uniform(-20.0, 1000.0)
        self.pv = random.uniform(-1000.0, 1000.0)
        self.battery = random.uniform(-1000.0, 1000.0)
        self.price = random.uniform(-5.0, 20.0)
        self.temp = random.uniform(-9.0, 50.0)
        self.day = random.randint(1, 31)
        self.month = random.randint(1, 12)
        self.hour = random.randint(0, 23)
        self.isholiday = random.randint(0, 1)
        self.humidity = random.uniform(0.0, 100.0)
        self.pressure = random.uniform(950.0, 1025.0)
        self.rainfall = random.uniform(0.0, 30.0)
        self.windspeed = random.uniform(0.0, 20.0)
        current_state["pv"]=np.array([self.pv], dtype=np.float32)
        current_state["battery"]=np.array([self.battery], dtype=np.float32)
        current_state["demand"]=np.array([self.demand], dtype=np.float32)
        current_state["price"]=np.array([self.price], dtype=np.float32)
        current_state["temp"]=np.array([self.temp], dtype=np.float32)
        current_state["soc"]=np.array([self.soc], dtype=np.float32)
        current_state["day"]=np.array([self.day], dtype=int)
        current_state["month"]=np.array([self.month], dtype=int)
        current_state["hour"]=np.array([self.hour], dtype=int)
        current_state["isholiday"]=np.array([self.isholiday], dtype=int)
        # current_state["humidity"]=np.array([self.humidity], dtype=np.float32)
        current_state["pressure"]=np.array([self.pressure], dtype=np.float32)
        current_state["rainfall"]=np.array([self.rainfall], dtype=np.float32)
        current_state["windspeed"]=np.array([self.windspeed], dtype=np.float32)
        current_state['demandforecast'] = np.array([random.uniform(-20.0, 1000.0), random.uniform(-20.0, 1000.0),
                                                    random.uniform(-20.0, 1000.0), random.uniform(-20.0, 1000.0)], dtype=np.float32)
        current_state['priceforecast'] = np.array([random.uniform(-20.0, 20.0), random.uniform(-20.0, 20.0),
                                                   random.uniform(-20.0, 20.0), random.uniform(-20.0, 20.0)],
                                                  dtype=np.float32)

        return (current_state, {})


    def render(self, mode='console'):
        pass

    def close(self):
        pass