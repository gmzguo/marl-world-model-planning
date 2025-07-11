from smacv2.env.starcraft2.wrapper import StarCraftCapabilityEnvWrapper # original smac v2 environment
import random
from gym.spaces import Discrete
import numpy as np
import yaml,os
# from pathlib import Path
def load_config_args(env_config_path, **kwargs):
    scenario_path = env_config_path
    with open(scenario_path, "r") as f:
        scenario_args = yaml.load(f, Loader=yaml.FullLoader)
    scenario_args.update(kwargs)
    return scenario_args

def get_scenario_path(all_args):
    all_names =  [name for name in os.listdir(all_args.env_config_base)]
    race = all_args.map_name.split('_')[-1]
    units = all_args.units.split('v')
    assert len(units) == 2, "Units must be in the format of 'XvY'"
    env_name = f"{race}_{units[0]}_vs_{units[1]}.yaml"
    assert env_name in all_names, f"Scenario {env_name} not found in {all_args.env_config_base}"
    return os.path.join(all_args.env_config_base, env_name)

class SMACv2(StarCraftCapabilityEnvWrapper):
    def __init__(self, all_args, **kwargs):
        # print(kwargs)
        print(all_args)
        env_config_path = get_scenario_path(all_args)
        scenario_args = load_config_args(env_config_path, **kwargs)
        super(SMACv2, self).__init__(**scenario_args["env_args"])
        self.action_space = []
        self.observation_space = []
        self.share_observation_space = []
        
        self.n_agents = self.env.n_agents
        print(self.env.get_obs_size())
        for i in range(self.env.n_agents):
            self.action_space.append(Discrete(self.env.n_actions))
            self.observation_space.append([self.env.get_obs_size()])
            self.share_observation_space.append([self.env.get_state_size()])

    def seed(self, seed):
        random.seed(seed)
        np.random.seed(seed)

    def reset(self):
        obs, state = super().reset()
        state = [state for i in range(self.env.n_agents)]
        avail_actions = [self.get_avail_agent_actions(i) for i in range(self.env.n_agents)]
        return obs, state, avail_actions

    def step(self, actions):
        reward, terminated, info = super().step(actions)
        local_obs = self.get_obs()
        state = self.get_state()
        global_state = [state] * self.env.n_agents
        rewards = [[reward]] * self.env.n_agents
        dones = [terminated] * self.env.n_agents
        infos = [info] * self.env.n_agents
        avail_actions = [self.get_avail_agent_actions(i) for i in range(self.env.n_agents)]
        
        bad_transition = True if self.env._episode_steps >= self.env.episode_limit else False
        for info in infos:
            info['bad_transition'] = bad_transition
            info["battles_won"] = self.env.battles_won
            info["battles_game"] = self.env.battles_game
            info["battles_draw"] = self.env.timeouts
            info["restarts"] = self.env.force_restarts
            info["won"] = self.env.win_counted
        return local_obs, global_state, rewards, dones, infos, avail_actions
