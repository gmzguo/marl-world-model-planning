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
        print(self.get_detailed_obs_size())
        for i in range(self.env.n_agents):
            self.action_space.append(Discrete(self.env.n_actions))
            self.observation_space.append([self.env.get_obs_size()])
            self.share_observation_space.append([self.env.get_state_size()])
            
    def get_detailed_obs_size(self):
        """Returns the size of the observation."""
        own_feats = self.env.get_obs_own_feats_size()
        move_feats = self.env.get_obs_move_feats_size()

        n_enemies, n_enemy_feats = self.env.get_obs_enemy_feats_size()
        n_allies, n_ally_feats = self.env.get_obs_ally_feats_size()

        enemy_feats = n_enemies * n_enemy_feats
        ally_feats = n_allies * n_ally_feats

        all_feats = move_feats + enemy_feats + ally_feats + own_feats

        timestep_feats = 0
        if self.env.obs_timestep_number:
            timestep_feats = 1
            all_feats += timestep_feats
        return {"move_feats":[1,move_feats],"enemy_feats":[n_enemies,n_enemy_feats],"ally_feats":[n_allies,n_ally_feats],"own_feats":[1,own_feats]}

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
