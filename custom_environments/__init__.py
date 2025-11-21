from gymnasium.envs.registration import register

register(
    id='house-v0',
    entry_point='custom_environments.basic_env.basic_env:BasicEnv'
)

register(
    id='customhouse-v0',
    entry_point='custom_environments.basic_env.basic_env:HouseEnvironmentWithBattery'
)

register(
    id='customhouseboxaction-v0',
    entry_point='custom_environments.basic_env.basic_env:HouseEnvBoxAction'
)

register(
    id='customhouseboxactionforecast-v0',
    entry_point='custom_environments.basic_env.basic_env:ForecastHouseBoxActionEnv'
)

register(
    id='customhouseforecast-v0',
    entry_point = 'custom_environments.basic_env.basic_env:ForecastHouseEnv'
)



