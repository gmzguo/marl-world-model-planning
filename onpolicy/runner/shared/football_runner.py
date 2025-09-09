from collections import defaultdict, deque
from itertools import chain
import os
import time

import imageio
import numpy as np
import torch
import wandb
import itertools

from onpolicy.utils.util import update_linear_schedule
from onpolicy.runner.shared.base_runner import Runner
from onpolicy.algorithms.utils.simple_policy_mcts import SimplePolicyMCTS
# World model imports
from onpolicy.algorithms.world_model import (
    CentralizedWorldModelReplayBuffer,
    Episode as WorldModelEpisode,
    create_world_model_dataloader
)
from onpolicy.algorithms.world_model.mappo_integration import MAPPOCentralizedWorldModelAdapter
from onpolicy.algorithms.world_model.gru_world_model import GRUWorldModel




def _t2n(x):
    return x.detach().cpu().numpy()

class FootballRunner(Runner):
    def __init__(self, config):
        super(FootballRunner, self).__init__(config)
        self.env_infos = defaultdict(list)

        # Initialize world model components if enabled
        self.world_model_buffer = None
        self.world_model_adapter = None
        self.world_model_current_episode = None
        self.world_model_dir = self.all_args.world_model_dir

        if hasattr(self.all_args, 'train_world_model') and self.all_args.train_world_model:
            self._init_world_model_components()
        
        if self.all_args.eval_with_pretrained_world_model:
            assert self.world_model_dir is not None, "World model directory must be provided for evaluation with world model"
            self.world_model = self._load_world_model()
    
    def _load_world_model(self) -> GRUWorldModel:
        """Load the trained world model."""
        world_model_path = os.path.join(self.world_model_dir, "world_model.pt")
        
        if not os.path.exists(world_model_path):
            raise FileNotFoundError(f"World model not found: {world_model_path}")
        
        checkpoint = torch.load(world_model_path, map_location=self.device)
        
        # Extract configuration from checkpoint
        obs_dim = 115  # GRF simple115v2
        
        # Infer parameters from model structure
        model_state = checkpoint.get('model_state_dict', checkpoint)
        print(f"World model path: {world_model_path}")
        if 'results_config2_large_stable' in world_model_path:
            hidden_dim = 512  # Default
            latent_dim = 256  # Default
            num_layers = 2
            max_seq_len = 5
        elif 'results_config3_aggressive' in world_model_path:
            hidden_dim = 256  # Default
            latent_dim = 128  # Default
            num_layers = 2
            max_seq_len = 2
        else:
            hidden_dim = 256  # Default
            latent_dim = 128  # Default
            num_layers = 2
            max_seq_len = 2
        # latent_dim = 128  # Default  
        # num_layers = 2    # Default
        # max_seq_len = 5   # Default
        predict_reward = 'reward_predictor.0.weight' in model_state
        predict_done = 'done_predictor.0.weight' in model_state
        
        # Create world model
        world_model = GRUWorldModel(
            obs_dim=obs_dim,
            action_dim=19,  # Single discrete action per agent
            num_agents=self.num_agents,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            num_layers=num_layers,
            max_seq_len=max_seq_len,
            predict_reward=predict_reward,
            predict_done=predict_done,
            device=self.device,
            use_action_embedding=True  # For football environment
        )
        
        # Load state dict
        if 'world_model' in checkpoint:
            world_model.load_state_dict(checkpoint['world_model'])
        elif 'model_state_dict' in checkpoint:
            world_model.load_state_dict(checkpoint['model_state_dict'])
        else:
            world_model.load_state_dict(checkpoint)
        
        world_model.to(self.device)
        world_model.eval()
        
        print(f"   World model loaded: obs_dim={obs_dim}")
        print(f"   Hidden: {hidden_dim}, Latent: {latent_dim}, Layers: {num_layers}")
        print(f"   Max seq len: {max_seq_len}, Predict reward: {predict_reward}, Predict done: {predict_done}")
        
        return world_model
    def _init_world_model_components(self):
        """Initialize world model buffer for episode collection."""
        print("Initializing world model buffer for episode collection...")

        # Get observation and action dimensions from environment
        obs_dim = 115  # GRF Simple115v2 observation dimension
        action_dim = 1  # Single discrete action per agent

        # World model configuration
        world_model_config = type('WMConfig', (), {
            'device': self.device,
            'modality': 'state',
            'obs_shape': (obs_dim,),
            'action_dim': self.num_agents * action_dim,  # Joint action dimension
            'episode_length': self.episode_length,
            'horizon': 5,
            'frame_stack': getattr(self.all_args, 'world_model_frame_stack', 1),
            'per_alpha': getattr(self.all_args, 'world_model_per_alpha', 0.6),
            'per_beta': getattr(self.all_args, 'world_model_per_beta', 0.4),
            'train_steps': 1000000,
            'max_buffer_size': getattr(self.all_args, 'world_model_max_buffer_size', 10000)
        })()
        
            # Pass external buffer if this runner has one (e.g., FootballRunner)
        
        # Initialize replay buffer for collecting complete episodes
        self.world_model_buffer = CentralizedWorldModelReplayBuffer(
            cfg=world_model_config,
            obs_dim=obs_dim,
            action_dim=action_dim,
            num_agents=self.num_agents,
            max_buffer_size=getattr(self.all_args, 'world_model_max_buffer_size', 10000),
            max_episode_length=self.episode_length,
            frame_stack=getattr(self.all_args, 'world_model_frame_stack', 1),
            device=self.device,
            use_per=getattr(self.all_args, 'world_model_use_per', True),
            per_alpha=getattr(self.all_args, 'world_model_per_alpha', 0.6),
            per_beta=getattr(self.all_args, 'world_model_per_beta', 0.4),
            normalize_obs=getattr(self.all_args, 'world_model_normalize_obs', True),
            normalize_rewards=getattr(self.all_args, 'world_model_normalize_rewards', True)
        )

        # Set up the world model adapter directly in the football runner
        # Don't use the trainer's setup since we want the centralized adapter with our external buffer
        self._setup_centralized_world_model_adapter()
        # Initialize current episode storage
        self.world_model_current_episode_obs = []
        self.world_model_current_episode_actions = []
        self.world_model_current_episode_rewards = []
        self.world_model_current_episode_dones = []

        print(f"World model buffer initialized for episode collection: max_buffer_size={getattr(self.all_args, 'world_model_max_buffer_size', 10000)}")

    def _setup_centralized_world_model_adapter(self):
        """Set up the centralized world model adapter directly with our external buffer."""
        if not hasattr(self.all_args, 'train_world_model') or not self.all_args.train_world_model:
            self.trainer.world_model_adapter = None
            return
            
        # Get dimensions from environment
        obs_dim =115  # GRF Simple115v2 observation dimension
        action_dim = 1 # Single discrete action per agent
        vocab_size = 19
        
        # Create the centralized adapter with our external buffer
        self.trainer.world_model_adapter = MAPPOCentralizedWorldModelAdapter(
            obs_dim=obs_dim,
            action_dim=action_dim,
            num_agents=self.num_agents,
            hidden_dim=getattr(self.all_args, 'world_model_hidden_dim', 256),
            latent_dim=getattr(self.all_args, 'world_model_latent_dim', 128),
            num_layers=getattr(self.all_args, 'world_model_num_layers', 2),
            learning_rate=getattr(self.all_args, 'world_model_lr', 1e-3),
            device=self.device,
            train_world_model=True,
            world_model_update_freq=getattr(self.all_args, 'world_model_update_freq', 1),
            max_seq_len=getattr(self.all_args, 'world_model_max_seq_len', 10),
            predict_reward=getattr(self.all_args, 'world_model_predict_reward', True),
            predict_done=getattr(self.all_args, 'world_model_predict_done', True),
            reward_loss_weight=getattr(self.all_args, 'world_model_reward_loss_weight', 1.0),
            done_loss_weight=getattr(self.all_args, 'world_model_done_loss_weight', 0.1),
            buffer_size=getattr(self.all_args, 'world_model_max_buffer_size', 10000),
            batch_size=getattr(self.all_args, 'world_model_batch_size', 32),
            normalize_obs=getattr(self.all_args, 'world_model_normalize_obs', True),
            normalize_rewards=getattr(self.all_args, 'world_model_normalize_rewards', True),
            use_per=getattr(self.all_args, 'world_model_use_per', True),
            per_alpha=getattr(self.all_args, 'world_model_per_alpha', 0.6),
            per_beta=getattr(self.all_args, 'world_model_per_beta', 0.4),
            frame_stack=getattr(self.all_args, 'world_model_frame_stack', 1),
            max_episode_length=self.episode_length,
            replay_buffer=self.world_model_buffer,  # Use our external buffer!
            horizon=getattr(self.all_args, 'world_model_horizon', 5),
            world_model_train_epochs=getattr(self.all_args, 'world_model_train_epochs', 10),
            vocab_size=vocab_size,
            env = "football",
        )
        
        print(f"🧠 Centralized World Model Adapter set up with external buffer")
        print(f"   Buffer episodes: {len(self.world_model_buffer.episodes)}")
        print(f"   Obs dim: {obs_dim}, Action dim: {action_dim}, Agents: {self.num_agents}")
        print(f"   Training epochs: {getattr(self.all_args, 'world_model_train_epochs', 10)}")

    def run(self):
        self.warmup()   

        start = time.time()
        episodes = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads

        for episode in range(episodes):
            if self.use_linear_lr_decay:
                self.trainer.policy.lr_decay(episode, episodes)

            # Determine if this episode should use MCTS for world model data collection
            total_num_steps = (episode + 1) * self.episode_length * self.n_rollout_threads
            use_mcts_for_world_model = (
                self.world_model_buffer is not None and 
                total_num_steps % (self.eval_interval // 2) == 0
            )
            
            if use_mcts_for_world_model:
                print(f"🌍 Episode {episode}: Using MCTS for world model data collection")
                self._run_episode_with_mcts_collection()
            else:
                # Standard MAPPO episode
                for step in range(self.episode_length):
                    # Sample actions
                    values, actions, action_log_probs, rnn_states, rnn_states_critic, actions_env = self.collect(step)

                    # Observe reward and next obs
                    obs, rewards, dones, infos = self.envs.step(actions_env)

                    data = obs, rewards, dones, infos, values, actions, action_log_probs, rnn_states, rnn_states_critic

                    # insert data into buffer
                    self.insert(data)

            if use_mcts_for_world_model:
                # Don't train MAPPO on MCTS episodes since they're not following MAPPO policy
                train_infos = {}
            else:
                # compute return and update network for MAPPO episodes only
                self.compute()
                train_infos = self.train()

            # Train world model periodically if we have enough data
            if (self.world_model_buffer is not None and 
                len(self.world_model_buffer.episodes) > 0 and 
                total_num_steps % self.eval_interval == 0):
                print(f"🧠 Training world model with {len(self.world_model_buffer.episodes)} episodes")
                world_model_losses = self._train_world_model()
                if world_model_losses:
                    train_infos.update(world_model_losses)

            # post process
            

            
            # save model
            if (total_num_steps % self.save_interval == 0 or episode == episodes - 1):
                self.save()

            # log information
            if total_num_steps % self.log_interval == 0:
                end = time.time()
                print("\n Env {} Algo {} Exp {} updates {}/{} episodes, total num timesteps {}/{}, FPS {}.\n"
                        .format(self.env_name,
                                self.algorithm_name,
                                self.experiment_name,
                                episode,
                                episodes,
                                total_num_steps,
                                self.num_env_steps,
                                int(total_num_steps / (end - start))))
                
                train_infos["average_episode_rewards"] = np.mean(self.buffer.rewards) * self.episode_length
                print("average episode rewards is {}".format(train_infos["average_episode_rewards"]))
                self.log_train(train_infos, total_num_steps)
                self.log_env(self.env_infos, total_num_steps)
                self.env_infos = defaultdict(list)

            # eval
            if total_num_steps % self.eval_interval == 0 and self.use_eval:
                # Generate a consistent seed for fair comparison between evaluation methods
                eval_seed = total_num_steps // self.eval_interval  # Deterministic seed based on eval iteration

                # Run both evaluations for fair comparison using the same seed
                eval_goal_std, eval_win_rate_std, eval_step_std = self.eval(total_num_steps, eval_seed)

                # World model-based evaluation (if world model is available)
                if self.all_args.eval_with_pretrained_world_model or self.trainer.world_model_adapter is not None:
                    try:
                        eval_goal_world_model, eval_win_rate_world_model, eval_step_world_model = self.eval_with_world_model(total_num_steps, n_candidates=getattr(self.all_args, 'world_model_eval_candidates', 3), eval_seed=eval_seed)
                        
                        # Log both evaluations on the same graphs for comparison
                        if self.use_wandb:
                            wandb.log({
                                "eval_goal/standard": eval_goal_std,
                                "eval_goal/world_model": eval_goal_world_model,
                                "eval_win_rate/standard": eval_win_rate_std, 
                                "eval_win_rate/world_model": eval_win_rate_world_model,
                                "eval_step/standard": eval_step_std,
                                "eval_step/world_model": eval_step_world_model
                            }, step=total_num_steps)
                        else:
                            self.writter.add_scalars("eval_goal", {
                                "standard": eval_goal_std,
                                "world_model": eval_goal_world_model
                            }, total_num_steps)
                            self.writter.add_scalars("eval_win_rate", {
                                "standard": eval_win_rate_std,
                                "world_model": eval_win_rate_world_model  
                            }, total_num_steps)
                            self.writter.add_scalars("eval_step", {
                                "standard": eval_step_std,
                                "world_model": eval_step_world_model
                            }, total_num_steps)
                            
                    except Exception as e:
                        print(f"World model evaluation failed: {e}")
                        # Log only standard evaluation if world model fails
                        if self.use_wandb:
                            wandb.log({
                                "eval_goal/standard": eval_goal_std,
                                "eval_win_rate/standard": eval_win_rate_std,
                                "eval_step/standard": eval_step_std
                            }, step=total_num_steps)
                        else:
                            self.writter.add_scalars("eval_goal", {"standard": eval_goal_std}, total_num_steps)
                            self.writter.add_scalars("eval_win_rate", {"standard": eval_win_rate_std}, total_num_steps)
                            self.writter.add_scalars("eval_step", {"standard": eval_step_std}, total_num_steps)
                else:
                    # Log only standard evaluation if no world model
                    if self.use_wandb:
                        wandb.log({
                            "eval_goal/standard": eval_goal_std,
                            "eval_win_rate/standard": eval_win_rate_std,
                            "eval_step/standard": eval_step_std
                        }, step=total_num_steps)
                    else:
                        self.writter.add_scalars("eval_goal", {"standard": eval_goal_std}, total_num_steps)
                        self.writter.add_scalars("eval_win_rate", {"standard": eval_win_rate_std}, total_num_steps)
                        self.writter.add_scalars("eval_step", {"standard": eval_step_std}, total_num_steps)


    def warmup(self):
        # reset env
        obs = self.envs.reset()

        # insert obs to buffer
        self.buffer.share_obs[0] = obs.copy()
        self.buffer.obs[0] = obs.copy()

        # World model initialization is handled in MCTS collection episodes only

    def _start_world_model_episode(self, initial_obs):
        """Start collecting a new episode for the world model."""
        # initial_obs should be shape [n_envs, n_agents, obs_dim] for all environments
        
        # Initialize episode storage lists if they don't exist
        if not hasattr(self, 'world_model_current_episode_obs'):
            self.world_model_current_episode_obs = []
            self.world_model_current_episode_actions = []
            self.world_model_current_episode_rewards = []
            self.world_model_current_episode_dones = []
        
        # Add initial observation to episode
        # Store full observation for all agents
        self.world_model_current_episode_obs.append(initial_obs.copy())

    def _collect_world_model_step(self, actions_env, rewards, dones):
        """Collect a single step for the current world model episode."""
        if self.world_model_buffer is None:
            return

        # Initialize episode storage if needed
        if not hasattr(self, 'world_model_current_episode_actions'):
            self.world_model_current_episode_actions = []
            self.world_model_current_episode_rewards = []
            self.world_model_current_episode_dones = []

        # Convert actions_env to proper format
        # actions_env is a list of [n_agents] arrays for each environment
        joint_actions = np.array(actions_env)  # (n_rollout_threads, num_agents)
        
        # Store current step data
        self.world_model_current_episode_actions.append(joint_actions.copy())
        self.world_model_current_episode_rewards.append(rewards.copy())
        self.world_model_current_episode_dones.append(dones.copy())

    def _finish_world_model_episode(self):
        """Finish the current episode and add it to the world model buffer."""
        if (self.world_model_buffer is None or 
            not hasattr(self, 'world_model_current_episode_obs') or 
            len(self.world_model_current_episode_obs) <= 1):
            return

        try:
            
            # Convert lists to numpy arrays
            obs_array = np.array(self.world_model_current_episode_obs)  # (episode_length+1, n_envs, n_agents, obs_dim)
            action_array = np.array(self.world_model_current_episode_actions)  # (episode_length, n_envs, n_agents)
            reward_array = np.array(self.world_model_current_episode_rewards)  # (episode_length, n_envs, n_agents, 1)
            done_array = np.array(self.world_model_current_episode_dones)  # (episode_length, n_envs, n_agents, 1)
            
            # Remove the last observation to match action/reward length
            obs_array = obs_array[:-1]  # Now (episode_length, n_envs, n_agents, obs_dim)
            
            # Process each environment and each agent separately
            # Each agent's observation becomes a separate episode since centralized obs can vary per agent
            n_envs = obs_array.shape[1]
            n_agents = obs_array.shape[2]
            episodes_added = 0
            
            for env_idx in range(n_envs):
                for agent_idx in range(n_agents):
                    # Extract data for this environment and agent
                    agent_obs = obs_array[:, env_idx, agent_idx, :]  # (episode_length, obs_dim)
                    env_actions = action_array[:, env_idx, :]  # (episode_length, n_agents) - joint actions
                    env_rewards = reward_array[:, env_idx, :, :]  # (episode_length, n_agents, 1)
                    env_dones = done_array[:, env_idx, :, None]  # (episode_length, n_agents, 1)
                    
                    # Convert to required format for world model
                    # Use individual agent rewards and dones (same for all agents in football, but consistent with agent-specific obs)
                    agent_rewards = env_rewards[:, agent_idx:agent_idx+1, :]  # (episode_length, 1, 1) -> squeeze to (episode_length, 1)
                    agent_dones = env_dones[:, agent_idx:agent_idx+1, :]      # (episode_length, 1, 1) -> squeeze to (episode_length, 1)
                    
                    # Squeeze to remove the middle dimension
                    agent_rewards = agent_rewards.squeeze(1)  # (episode_length, 1)
                    agent_dones = agent_dones.squeeze(1).astype(np.float32)    # (episode_length, 1)
                    
                    # Create episode with this agent's observations, joint actions, and agent's rewards/dones
                    episode = WorldModelEpisode(
                        obs=agent_obs,      # (episode_length, obs_dim) - agent's specific observations
                        action=env_actions, # (episode_length, n_agents) - joint actions
                        reward=agent_rewards, # (episode_length, 1) - agent's specific reward
                        done=agent_dones    # (episode_length, 1) - agent's specific done
                    )
                    
                    self.world_model_buffer.add_episode(episode)
                    episodes_added += 1
            
            print(f"✅ {episodes_added} world model episodes collected (length={len(obs_array)}), buffer_size={len(self.world_model_buffer.episodes)}")

        except Exception as e:
            print(f"❌ Failed to finish world model episode: {e}")
            import traceback
            traceback.print_exc()

        # Reset for next episode
        self.world_model_current_episode_obs = []
        self.world_model_current_episode_actions = []
        self.world_model_current_episode_rewards = []
        self.world_model_current_episode_dones = []

    @torch.no_grad()
    def collect(self, step):
        self.trainer.prep_rollout()

        # # Get current observation for world model before taking action
        # current_obs = self.buffer.share_obs[step]

        # [n_envs, n_agents, ...] -> [n_envs*n_agents, ...]
        values, actions, action_log_probs, rnn_states, rnn_states_critic = self.trainer.policy.get_actions(
            np.concatenate(self.buffer.share_obs[step]),
            np.concatenate(self.buffer.obs[step]),
            np.concatenate(self.buffer.rnn_states[step]),
            np.concatenate(self.buffer.rnn_states_critic[step]),
            np.concatenate(self.buffer.masks[step])
        )

        # [n_envs*n_agents, ...] -> [n_envs, n_agents, ...]
        values = np.array(np.split(_t2n(values), self.n_rollout_threads))
        actions = np.array(np.split(_t2n(actions), self.n_rollout_threads))
        action_log_probs = np.array(np.split(_t2n(action_log_probs), self.n_rollout_threads))
        rnn_states = np.array(np.split(_t2n(rnn_states), self.n_rollout_threads))
        rnn_states_critic = np.array(np.split(_t2n(rnn_states_critic), self.n_rollout_threads))

        actions_env = [actions[idx, :, 0] for idx in range(self.n_rollout_threads)]
        return values, actions, action_log_probs, rnn_states, rnn_states_critic, actions_env


    def insert(self, data):
        obs, rewards, dones, infos, values, actions, action_log_probs, rnn_states, rnn_states_critic = data

        # update env_infos if done
        dones_env = np.all(dones, axis=-1)
        if np.any(dones_env):
            for done, info in zip(dones_env, infos):
                if done:
                    self.env_infos["goal"].append(info["score_reward"])
                    if info["score_reward"] > 0:
                        self.env_infos["win_rate"].append(1)
                    else:
                        self.env_infos["win_rate"].append(0)
                    self.env_infos["steps"].append(info["max_steps"] - info["steps_left"])

        # reset rnn and mask args for done envs
        rnn_states[dones_env == True] = np.zeros(((dones_env == True).sum(), self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
        rnn_states_critic[dones_env == True] = np.zeros(((dones_env == True).sum(), self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
        masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        masks[dones_env == True] = np.zeros(((dones_env == True).sum(), self.num_agents, 1), dtype=np.float32)

        self.buffer.insert(
            share_obs=obs,
            obs=obs,
            rnn_states_actor=rnn_states,
            rnn_states_critic=rnn_states_critic,
            actions=actions,
            action_log_probs=action_log_probs,
            value_preds=values,
            rewards=rewards,
            masks=masks
        )





    def log_env(self, env_infos, total_num_steps):
        for k, v in env_infos.items():
            if len(v) > 0:
                if self.use_wandb:
                    wandb.log({k: np.mean(v)}, step=total_num_steps)
                else:
                    self.writter.add_scalars(k, {k: np.mean(v)}, total_num_steps)    

    @torch.no_grad()
    def eval(self, total_num_steps, eval_seed=None):
        # reset envs and init rnn and mask
        eval_obs = self.eval_envs.reset()
        eval_rnn_states = np.zeros((self.n_eval_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
        eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)

        # init eval goals
        num_done = 0
        eval_goals = np.zeros(self.all_args.eval_episodes)
        eval_win_rates = np.zeros(self.all_args.eval_episodes)
        eval_steps = np.zeros(self.all_args.eval_episodes)
        step = 0
        quo = self.all_args.eval_episodes // self.n_eval_rollout_threads
        rem = self.all_args.eval_episodes % self.n_eval_rollout_threads
        done_episodes_per_thread = np.zeros(self.n_eval_rollout_threads, dtype=int)
        eval_episodes_per_thread = done_episodes_per_thread + quo
        eval_episodes_per_thread[:rem] += 1
        unfinished_thread = (done_episodes_per_thread != eval_episodes_per_thread)

        # loop until enough episodes
        while num_done < self.all_args.eval_episodes and step < self.episode_length:
            # get actions
            self.trainer.prep_rollout()

            # [n_envs, n_agents, ...] -> [n_envs*n_agents, ...]
            eval_actions, eval_rnn_states = self.trainer.policy.act(
                np.concatenate(eval_obs),
                np.concatenate(eval_rnn_states),
                np.concatenate(eval_masks),
                deterministic=self.all_args.eval_deterministic
            )
            
            # [n_envs*n_agents, ...] -> [n_envs, n_agents, ...]
            eval_actions = np.array(np.split(_t2n(eval_actions), self.n_eval_rollout_threads))
            eval_rnn_states = np.array(np.split(_t2n(eval_rnn_states), self.n_eval_rollout_threads))

            eval_actions_env = [eval_actions[idx, :, 0] for idx in range(self.n_eval_rollout_threads)]

            # step
            eval_obs, eval_rewards, eval_dones, eval_infos = self.eval_envs.step(eval_actions_env)

            # update goals if done
            eval_dones_env = np.all(eval_dones, axis=-1)
            eval_dones_unfinished_env = eval_dones_env[unfinished_thread]
            if np.any(eval_dones_unfinished_env):
                for idx_env in range(self.n_eval_rollout_threads):
                    if unfinished_thread[idx_env] and eval_dones_env[idx_env]:
                        eval_goals[num_done] = eval_infos[idx_env]["score_reward"]
                        eval_win_rates[num_done] = 1 if eval_infos[idx_env]["score_reward"] > 0 else 0
                        eval_steps[num_done] = eval_infos[idx_env]["max_steps"] - eval_infos[idx_env]["steps_left"]
                        # print("episode {:>2d} done by env {:>2d}: {}".format(num_done, idx_env, eval_infos[idx_env]["score_reward"]))
                        num_done += 1
                        done_episodes_per_thread[idx_env] += 1
            unfinished_thread = (done_episodes_per_thread != eval_episodes_per_thread)

            # reset rnn and masks for done envs
            eval_rnn_states[eval_dones_env == True] = np.zeros(((eval_dones_env == True).sum(), self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
            eval_masks = np.ones((self.all_args.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)
            eval_masks[eval_dones_env == True] = np.zeros(((eval_dones_env == True).sum(), self.num_agents, 1), dtype=np.float32)
            step += 1

        # get expected goal
        eval_goal = np.mean(eval_goals)
        eval_win_rate = np.mean(eval_win_rates)
        eval_step = np.mean(eval_steps)
    
        # print but don't log here anymore (will be logged together with world model evaluation)
        print("eval (standard) expected goal is {}.".format(eval_goal))
        
        # Return the values instead of logging directly
        return eval_goal, eval_win_rate, eval_step

    @torch.no_grad()
    def eval_with_world_model(self, total_num_steps, n_candidates=3,eval_seed=None):
        """
        Evaluation with centralized world model communication using GRU memory.
        Each agent generates n best action candidates, then evaluates n^2 joint actions
        using the world model (with proper memory/hidden state) with reward+value to choose the best joint action.
        
        Args:
            total_num_steps: Current training step
            n_candidates: Number of action candidates per agent (default 3)
        """
        # if not hasattr(self.trainer, 'world_model_adapter') or self.trainer.world_model_adapter is None:
        #     print("Warning: World model not available. Falling back to standard evaluation.")
        #     return self.eval(total_num_steps)
        
        # Initialize diagnostic tracking
        self.diagnostic_data = {
            'world_model_errors': [],
            'reward_prediction_errors': [],
            'value_prediction_errors': [],
            'actual_rewards': [],
            'predicted_rewards': [],
            'actual_values': [],
            'predicted_values': [],
            'step_count': 0
        }
        
        # reset envs and init rnn and mask
        eval_obs = self.eval_envs.reset()
        eval_rnn_states = np.zeros((self.n_eval_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
        eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)
        eval_rnn_states_critic = np.zeros((self.n_eval_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
        
        # Initialize world model hidden states for each environment
        world_model_hidden_states = self._initialize_world_model_hidden_states()

        # init eval goals
        num_done = 0
        eval_goals = np.zeros(self.all_args.eval_episodes)
        eval_win_rates = np.zeros(self.all_args.eval_episodes)
        eval_steps = np.zeros(self.all_args.eval_episodes)
        step = 0
        quo = self.all_args.eval_episodes // self.n_eval_rollout_threads
        rem = self.all_args.eval_episodes % self.n_eval_rollout_threads
        done_episodes_per_thread = np.zeros(self.n_eval_rollout_threads, dtype=int)
        eval_episodes_per_thread = done_episodes_per_thread + quo
        eval_episodes_per_thread[:rem] += 1
        unfinished_thread = (done_episodes_per_thread != eval_episodes_per_thread)

        # loop until enough episodes
        while num_done < self.all_args.eval_episodes and step < self.episode_length:
            # Generate action candidates for each agent
            # Use MCTS for action selection

            
            # Get the observation normalizer for world model
            obs_normalizer = None
            if (hasattr(self.trainer, 'world_model_adapter') and 
                hasattr(self.trainer.world_model_adapter, 'normalize_obs') and
                self.trainer.world_model_adapter.normalize_obs):
                obs_normalizer = self.trainer.world_model_adapter
            elif (hasattr(self, 'world_model_buffer') and 
                  hasattr(self.world_model_buffer, 'normalize_obs') and
                  self.world_model_buffer.normalize_obs):
                obs_normalizer = self.world_model_buffer
            
            if not self.all_args.eval_with_pretrained_world_model:
                world_model = self.trainer.world_model_adapter.world_model
            else:
                world_model = self.world_model

            # Initialize Simple MCTS (quick to test)
            mcts = SimplePolicyMCTS(
                policy=self.trainer.policy,
                world_model=world_model,
                num_simulations=getattr(self.all_args, 'mcts_num_simulations', 20),
                max_depth=getattr(self.all_args, 'mcts_max_depth', 3),
                k_children=getattr(self.all_args, 'mcts_k_children', 3),
                c_puct=getattr(self.all_args, 'mcts_c_puct', 1.0),
                device=self.device,
                # Optional robustness tricks
                use_uncertainty_filter=getattr(self.all_args, 'mcts_use_uncertainty', False),
                uncertainty_threshold=getattr(self.all_args, 'mcts_uncertainty_threshold', 0.5),
                # Value normalization
                value_normalizer=getattr(self.trainer, 'value_normalizer', None),
                # Observation normalization for world model
                obs_normalizer=obs_normalizer
            )
            
            # Process each environment in parallel
            n_envs = eval_obs.shape[0]
            best_joint_actions = np.zeros((n_envs, self.num_agents, 1))  # Assuming discrete actions
            updated_hidden_states = torch.zeros_like(world_model_hidden_states)
            
            for env_idx in range(n_envs):
                # Extract data for this environment
                env_obs = eval_obs[env_idx]     # [n_agents, obs_dim]
                env_rnn_states = eval_rnn_states[env_idx]  # Actor RNN states
                env_rnn_critic = eval_rnn_states_critic[env_idx]
                env_masks = eval_masks[env_idx]
                env_hidden = world_model_hidden_states[env_idx]
                
                # Run MCTS search (MCTS will handle observation normalization internally)
                best_action, new_hidden = mcts.search(
                    obs=env_obs,  # Pass raw observations - MCTS will normalize internally for world model
                    rnn_states_actor=env_rnn_states,
                    rnn_states_critic=env_rnn_critic,
                    masks=env_masks,
                    world_model_hidden_states=env_hidden
                )
                
                # Store results
                best_joint_actions[env_idx] = best_action[0].reshape(self.num_agents, 1)
                updated_hidden_states[env_idx] = new_hidden
            
            world_model_hidden_states = updated_hidden_states
            
            # # DIAGNOSTIC: Collect world model predictions vs reality
            # if step % 10 == 0:  # Sample every 10 steps to avoid overhead
            #     self._collect_diagnostic_data(eval_obs, best_joint_actions, eval_rnn_states_critic, eval_masks, world_model_hidden_states[:,:,0:1,:].contiguous())
            
            # Update RNN states based on selected actions
            eval_rnn_states, eval_rnn_states_critic = self._update_rnn_states_with_actions(
                eval_obs, best_joint_actions, eval_rnn_states, eval_rnn_states_critic, eval_masks
            )

            eval_actions_env = [best_joint_actions[idx, :, 0].astype(np.int32) for idx in range(self.n_eval_rollout_threads)]

            # step
            eval_obs_new, eval_rewards, eval_dones, eval_infos = self.eval_envs.step(eval_actions_env)
            
            # DIAGNOSTIC: Update with actual results
            # if step % 10 == 0:
            #     self._update_diagnostic_data_with_reality(eval_obs, eval_obs_new, eval_rewards, eval_dones, best_joint_actions, eval_rnn_states_critic, eval_masks)
            
            eval_obs = eval_obs_new

            # update goals if done
            # Handle different possible shapes of eval_dones
            if len(eval_dones.shape) == 3:  # [n_envs, n_agents, 1]
                eval_dones_env = np.all(eval_dones, axis=(1, 2))  # [n_envs]
            else:  # [n_envs, n_agents] 
                eval_dones_env = np.all(eval_dones, axis=-1)  # [n_envs]
                
            eval_dones_unfinished_env = eval_dones_env[unfinished_thread]
            if np.any(eval_dones_unfinished_env):
                for idx_env in range(self.n_eval_rollout_threads):
                    if unfinished_thread[idx_env] and eval_dones_env[idx_env]:
                        eval_goals[num_done] = eval_infos[idx_env]["score_reward"]
                        eval_win_rates[num_done] = 1 if eval_infos[idx_env]["score_reward"] > 0 else 0
                        eval_steps[num_done] = eval_infos[idx_env]["max_steps"] - eval_infos[idx_env]["steps_left"]
                        num_done += 1
                        done_episodes_per_thread[idx_env] += 1
            unfinished_thread = (done_episodes_per_thread != eval_episodes_per_thread)

            # reset rnn and masks for done envs
            eval_rnn_states[eval_dones_env == True] = np.zeros(((eval_dones_env == True).sum(), self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
            eval_rnn_states_critic[eval_dones_env == True] = np.zeros(((eval_dones_env == True).sum(), self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
            eval_masks = np.ones((self.all_args.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)
            eval_masks[eval_dones_env == True] = np.zeros(((eval_dones_env == True).sum(), self.num_agents, 1), dtype=np.float32)
            
            # IMPORTANT: Reset world model hidden states for done environments
            world_model_hidden_states = self._reset_world_model_hidden_states_for_done_envs(
                world_model_hidden_states, eval_dones_env
            )
            
            step += 1

        # get expected goal
        eval_goal = np.mean(eval_goals)
        eval_win_rate = np.mean(eval_win_rates)
        eval_step = np.mean(eval_steps)
    
        # DIAGNOSTIC: Print accuracy analysis
        # self._print_diagnostic_summary(total_num_steps)
    
        # print but don't log here anymore (will be logged together with standard evaluation)
        print("eval (world model with memory) expected goal is {}.".format(eval_goal))
        
        # Return the values instead of logging directly
        return eval_goal, eval_win_rate, eval_step

    def log_world_model_losses(self, train_infos, total_num_steps):
        """
        Log world model specific losses more frequently than regular training logs.
        
        Args:
            train_infos: Dictionary containing training information including world model losses
            total_num_steps: Current training step
        """
        world_model_info = {}
        
        # Extract world model related metrics from train_infos
        for key, value in train_infos.items():
            if key.startswith('world_model_'):
                world_model_info[key] = value
        
        # Only log if we have world model information
        if world_model_info:
            if self.use_wandb:
                wandb.log(world_model_info, step=total_num_steps)
            else:
                for key, value in world_model_info.items():
                    self.writter.add_scalars(key, {key: value}, total_num_steps)
            
            # Print world model losses for monitoring
            if 'world_model_total_loss' in world_model_info:
                print(f"World Model - Step {total_num_steps}: "
                      f"Total Loss: {world_model_info['world_model_total_loss']:.6f}")
                
                if 'world_model_state_loss' in world_model_info:
                    print(f"  State Loss: {world_model_info['world_model_state_loss']:.6f}")
                if 'world_model_reward_loss' in world_model_info:
                    print(f"  Reward Loss: {world_model_info['world_model_reward_loss']:.6f}")
                if 'world_model_done_loss' in world_model_info:
                    print(f"  Done Loss: {world_model_info['world_model_done_loss']:.6f}")

    def _generate_action_candidates(self, obs, rnn_states, masks, n_candidates):
        """
        Generate n action candidates for each agent using configurable strategies:
        
        Strategy 1 (default): Top-k most likely actions from policy
        Strategy 2: Hybrid (deterministic + sampling)  
        Strategy 3: Pure sampling (original)
        
        Args:
            obs: observations [n_envs, n_agents, obs_dim]
            rnn_states: RNN states [n_envs, n_agents, recurrent_N, hidden_size]
            masks: masks [n_envs, n_agents, 1]
            n_candidates: number of candidates per agent
            
        Returns:
            action_candidates: [n_envs, n_agents, n_candidates, action_dim]
        """
        self.trainer.prep_rollout()
        
        # Check which strategy to use
        use_top_k = getattr(self.all_args, 'world_model_eval_use_top_k', True)
        use_deterministic_first = getattr(self.all_args, 'world_model_eval_deterministic_first', True)
        
        if use_top_k:
            return self._generate_top_k_action_candidates(obs, rnn_states, masks, n_candidates)
        elif use_deterministic_first:
            return self._generate_hybrid_action_candidates(obs, rnn_states, masks, n_candidates)
        else:
            return self._generate_sampled_action_candidates(obs, rnn_states, masks, n_candidates)
    
    def _generate_top_k_action_candidates(self, obs, rnn_states, masks, n_candidates):
        """
        Generate top-k most likely actions from the policy.
        This gives the policy's actual preferred actions rather than random samples.
        """
        # Flatten for policy input
        obs_flat = np.concatenate(obs)  # [n_envs*n_agents, obs_dim]
        rnn_states_flat = np.concatenate(rnn_states)  # [n_envs*n_agents, recurrent_N, hidden_size]
        masks_flat = np.concatenate(masks)  # [n_envs*n_agents, 1]
        
        # Get action probabilities from the policy
        action_probs = self._get_action_probabilities(obs_flat, rnn_states_flat, masks_flat)
        
        # Get top-k actions for each agent
        top_k_actions = torch.topk(action_probs, n_candidates, dim=-1).indices  # [n_envs*n_agents, n_candidates]
        
        # Convert to numpy and reshape
        top_k_actions_np = _t2n(top_k_actions)
        
        # Reshape to [n_envs, n_agents, n_candidates, action_dim]
        action_candidates = np.array(np.split(top_k_actions_np, self.n_eval_rollout_threads))
        action_candidates = action_candidates.reshape(self.n_eval_rollout_threads, self.num_agents, n_candidates, 1)
        
        return action_candidates
    
    def _generate_hybrid_action_candidates(self, obs, rnn_states, masks, n_candidates):
        """
        Generate hybrid candidates: deterministic first + sampling.
        """
        # Flatten for policy input
        obs_flat = np.concatenate(obs)  # [n_envs*n_agents, obs_dim]
        rnn_states_flat = np.concatenate(rnn_states)  # [n_envs*n_agents, recurrent_N, hidden_size]
        masks_flat = np.concatenate(masks)  # [n_envs*n_agents, 1]
        
        action_candidates_list = []
        
        # First candidate: deterministic (best action) - matches standard eval
        deterministic_actions, _ = self.trainer.policy.act(
            obs_flat,
            rnn_states_flat,
            masks_flat,
            deterministic=True  # Get the policy's preferred action
        )
        actions_np = _t2n(deterministic_actions)
        actions_reshaped = np.array(np.split(actions_np, self.n_eval_rollout_threads))
        action_candidates_list.append(actions_reshaped)
        
        # Remaining candidates: stochastic sampling for diversity
        for _ in range(n_candidates - 1):
            actions, _ = self.trainer.policy.act(
                obs_flat,
                rnn_states_flat,
                masks_flat,
                deterministic=False  # Sample to get diverse candidates
            )
            # Convert to numpy and reshape
            actions_np = _t2n(actions)
            actions_reshaped = np.array(np.split(actions_np, self.n_eval_rollout_threads))
            action_candidates_list.append(actions_reshaped)
        
        # Stack to get [n_envs, n_agents, n_candidates, action_dim]
        action_candidates = np.stack(action_candidates_list, axis=2)
        
        return action_candidates
    
    def _generate_sampled_action_candidates(self, obs, rnn_states, masks, n_candidates):
        """
        Generate all candidates via sampling (original behavior).
        """
        # Flatten for policy input
        obs_flat = np.concatenate(obs)  # [n_envs*n_agents, obs_dim]
        rnn_states_flat = np.concatenate(rnn_states)  # [n_envs*n_agents, recurrent_N, hidden_size]
        masks_flat = np.concatenate(masks)  # [n_envs*n_agents, 1]
        
        action_candidates_list = []
        
        # All candidates: stochastic sampling
        for _ in range(n_candidates):
            actions, _ = self.trainer.policy.act(
                obs_flat,
                rnn_states_flat,
                masks_flat,
                deterministic=False  # Sample to get diverse candidates
            )
            # Convert to numpy and reshape
            actions_np = _t2n(actions)
            actions_reshaped = np.array(np.split(actions_np, self.n_eval_rollout_threads))
            action_candidates_list.append(actions_reshaped)
        
        # Stack to get [n_envs, n_agents, n_candidates, action_dim]
        action_candidates = np.stack(action_candidates_list, axis=2)
        
        return action_candidates
    
    def _get_action_probabilities(self, obs_flat, rnn_states_flat, masks_flat):
        """
        Get action probabilities from the policy network.
        """
        obs_tensor = torch.FloatTensor(obs_flat).to(self.device)
        rnn_states_tensor = torch.FloatTensor(rnn_states_flat).to(self.device)
        masks_tensor = torch.FloatTensor(masks_flat).to(self.device)
        
        with torch.no_grad():
            # Get actor features (same as in actor.forward)
            if hasattr(self.trainer.policy.actor, '_attention_obs_encoding') and self.trainer.policy.actor._attention_obs_encoding:
                # Handle attention encoding case
                actor_features = self.trainer.policy.actor.base(obs_tensor)
            else:
                actor_features = self.trainer.policy.actor.base(obs_tensor)
            
            # Handle RNN if present
            if self.trainer.policy.actor._use_naive_recurrent_policy or self.trainer.policy.actor._use_recurrent_policy:
                actor_features, _ = self.trainer.policy.actor.rnn(actor_features, rnn_states_tensor, masks_tensor)
            
            # Get action probabilities from ACT layer
            action_probs = self.trainer.policy.actor.act.get_probs(actor_features)
            
        return action_probs

    def _initialize_world_model_hidden_states(self, n_envs=None):
        """
        Initialize world model hidden states for environments.
        
        Args:
            n_envs: Number of environments. If None, defaults to n_eval_rollout_threads.
        
        Returns:
            world_model_hidden_states: [n_envs, num_layers, num_agents, hidden_dim]
        """
        if n_envs is None:
            n_envs = self.n_eval_rollout_threads
            
        # Get world model architecture details
        if not self.all_args.eval_with_pretrained_world_model:
            world_model = self.trainer.world_model_adapter.world_model
            num_layers = world_model.num_layers
            hidden_dim = world_model.hidden_dim
        else:
            world_model = self.world_model
            num_layers = world_model.num_layers
            hidden_dim = world_model.hidden_dim
        
        # Initialize hidden states for each environment (batch_size=1 per env)
        # Use zeros to match training behavior (PyTorch GRU defaults to zeros when hidden=None)
        hidden_states = torch.zeros(
            n_envs, num_layers, self.num_agents, hidden_dim,
            device=self.device
        )
        
        return hidden_states

    def _reset_world_model_hidden_states_for_done_envs(self, world_model_hidden_states, dones_env):
        """
        Reset world model hidden states for environments that are done.
        
        Args:
            world_model_hidden_states: Current hidden states [n_envs, num_layers, num_agents, hidden_dim]
            dones_env: Boolean array indicating which environments are done [n_envs]
            
        Returns:
            Updated hidden states
        """
        # Reset hidden states for done environments
        n_envs = world_model_hidden_states.shape[0]  # Get actual number of environments
        for env_idx in range(n_envs):
            if env_idx < len(dones_env) and dones_env[env_idx]:
                world_model_hidden_states[env_idx].zero_()
        
        return world_model_hidden_states

    def _select_best_joint_actions_with_world_model_memory(self, obs, action_candidates, rnn_states_critic, masks, world_model_hidden_states):
        """
        Select best joint actions by evaluating all combinations using world model WITH MEMORY.
        OPTIMIZED: Uses both joint action parallelization and environment parallelization.
        
        Args:
            obs: current observations [n_envs, n_agents, obs_dim]
            action_candidates: [n_envs, n_agents, n_candidates, action_dim]
            rnn_states_critic: critic RNN states [n_envs, n_agents, recurrent_N, hidden_size]
            masks: masks [n_envs, n_agents, 1]
            world_model_hidden_states: GRU hidden states [n_envs, num_layers, 1, hidden_dim]
            
        Returns:
            best_actions: [n_envs, n_agents, action_dim]
            updated_hidden_states: Updated world model hidden states
        """
        n_envs, n_agents, n_candidates, action_dim = action_candidates.shape
        
        # Strategy 1: Batch joint action evaluation across all environments
        return self._parallel_batch_evaluate_all_envs(
            obs, action_candidates, rnn_states_critic, masks, world_model_hidden_states
        )

    def _parallel_batch_evaluate_all_envs(self, obs, action_candidates, rnn_states_critic, masks, world_model_hidden_states):
        """
        MCTS-based action selection for all environments.
        Uses Monte Carlo Tree Search with world model for better planning.
        
        Args:
            obs: [n_envs, n_agents, obs_dim]
            action_candidates: [n_envs, n_agents, n_candidates, action_dim]
            rnn_states_critic: [n_envs, n_agents, recurrent_N, hidden_size]
            masks: [n_envs, n_agents, 1]
            world_model_hidden_states: [n_envs, num_layers, 1, hidden_dim]
            
        Returns:
            best_actions: [n_envs, n_agents, action_dim]
            updated_hidden_states: Updated world model hidden states
        """
        n_envs, n_agents, n_candidates, action_dim = action_candidates.shape
        n_combinations = n_candidates ** n_agents
        
        # Memory optimization: Process in chunks if batch size is too large
        max_batch_size = getattr(self.all_args, 'world_model_eval_max_batch_size', 512)  # Configurable
        total_evaluations = n_envs * n_combinations
        
        if total_evaluations <= max_batch_size:
            # Small enough to process all at once
            return self._batch_evaluate_all_combinations(
                obs, action_candidates, rnn_states_critic, masks, world_model_hidden_states
            )
        else:
            # Too large, process in chunks
            return self._chunked_batch_evaluate(
                obs, action_candidates, rnn_states_critic, masks, world_model_hidden_states, max_batch_size
            )

    def _batch_evaluate_all_combinations(self, obs, action_candidates, rnn_states_critic, masks, world_model_hidden_states):
        """Standard batch evaluation when batch size is manageable."""
        n_envs, n_agents, n_candidates, action_dim = action_candidates.shape
        
        # Generate all joint action combinations for all environments
        all_joint_actions = self._generate_all_joint_actions_batch(action_candidates)  # [n_envs, n_combinations, n_agents, action_dim]
        
        # Batch evaluate all combinations across all environments
        all_scores, all_new_hidden_states = self._batch_evaluate_joint_actions_parallel(
            obs, all_joint_actions, rnn_states_critic, masks, world_model_hidden_states
        )  # [n_envs, n_combinations], [n_envs, n_combinations, num_layers, 1, hidden_dim]
        
        # Select best actions for each environment
        best_actions = np.zeros((n_envs, n_agents, action_dim))
        updated_hidden_states = torch.zeros_like(world_model_hidden_states)
        
        for env_idx in range(n_envs):
            # Find best combination for this environment
            best_comb_idx = np.argmax(all_scores[env_idx])
            best_actions[env_idx] = all_joint_actions[env_idx, best_comb_idx]
            updated_hidden_states[env_idx] = all_new_hidden_states[env_idx, best_comb_idx]
        
        return best_actions, updated_hidden_states

    def _chunked_batch_evaluate(self, obs, action_candidates, rnn_states_critic, masks, world_model_hidden_states, max_batch_size):
        """
        MEMORY OPTIMIZATION: Process environments in chunks to avoid memory overflow.
        """
        n_envs, n_agents, n_candidates, action_dim = action_candidates.shape
        n_combinations = n_candidates ** n_agents
        
        # Calculate optimal chunk size
        combinations_per_chunk = max_batch_size // n_combinations
        combinations_per_chunk = max(1, combinations_per_chunk)  # At least 1 environment per chunk
        
        best_actions = np.zeros((n_envs, n_agents, action_dim))
        updated_hidden_states = torch.zeros_like(world_model_hidden_states)
        
        # Process environments in chunks
        for start_env in range(0, n_envs, combinations_per_chunk):
            end_env = min(start_env + combinations_per_chunk, n_envs)
            
            # Extract chunk
            chunk_obs = obs[start_env:end_env]
            chunk_candidates = action_candidates[start_env:end_env]
            chunk_rnn_critic = rnn_states_critic[start_env:end_env]
            chunk_masks = masks[start_env:end_env]
            chunk_hidden_states = world_model_hidden_states[start_env:end_env]
            
            # Process chunk
            chunk_best_actions, chunk_updated_hidden_states = self._batch_evaluate_all_combinations(
                chunk_obs, chunk_candidates, chunk_rnn_critic, chunk_masks, chunk_hidden_states
            )
            
            # Store results
            best_actions[start_env:end_env] = chunk_best_actions
            updated_hidden_states[start_env:end_env] = chunk_updated_hidden_states
        
        return best_actions, updated_hidden_states

    def _generate_all_joint_actions_batch(self, action_candidates):
        """
        Generate all joint action combinations for all environments in batch.
        
        Args:
            action_candidates: [n_envs, n_agents, n_candidates, action_dim]
            
        Returns:
            all_joint_actions: [n_envs, n_combinations, n_agents, action_dim]
        """
        n_envs, n_agents, n_candidates, action_dim = action_candidates.shape
        n_combinations = n_candidates ** n_agents
        
        all_joint_actions = np.zeros((n_envs, n_combinations, n_agents, action_dim))
        
        # Generate combinations using itertools.product
        for env_idx in range(n_envs):
            env_candidates = action_candidates[env_idx]  # [n_agents, n_candidates, action_dim]
            
            combinations = list(itertools.product(*[range(n_candidates) for _ in range(n_agents)]))
            
            for comb_idx, combination in enumerate(combinations):
                joint_action = np.array([env_candidates[agent_idx, cand_idx] 
                                       for agent_idx, cand_idx in enumerate(combination)])
                all_joint_actions[env_idx, comb_idx] = joint_action
        
        return all_joint_actions

    def _batch_evaluate_joint_actions_parallel(self, obs, all_joint_actions, rnn_states_critic, masks, world_model_hidden_states):
        """
        CORE PARALLELIZATION: Evaluate all joint actions across all environments in parallel.
        
        Args:
            obs: [n_envs, n_agents, obs_dim]
            all_joint_actions: [n_envs, n_combinations, n_agents, action_dim]
            rnn_states_critic: [n_envs, n_agents, recurrent_N, hidden_size]
            masks: [n_envs, n_agents, 1]
            world_model_hidden_states: [n_envs, num_layers, 1, hidden_dim]
            
        Returns:
            scores: [n_envs, n_combinations] - scores for each joint action in each environment
            new_hidden_states: [n_envs, n_combinations, num_layers, 1, hidden_dim] - updated hidden states
        """
        n_envs, n_combinations, n_agents, action_dim = all_joint_actions.shape
        obs_dim = obs.shape[-1]
        
        # Reshape for batch processing
        # Create mega-batch: [n_envs * n_combinations, ...]
        batch_size = n_envs * n_combinations
        
        # Prepare batch inputs for world model
        batch_states = np.zeros((batch_size, obs_dim))
        batch_actions = np.zeros((batch_size, n_agents * action_dim))
        batch_hidden_states = torch.zeros((batch_size, *world_model_hidden_states.shape[1:]), device=self.device).contiguous()
        
        # Prepare batch inputs for critic evaluation
        batch_rnn_states_critic = np.zeros((batch_size, n_agents, rnn_states_critic.shape[2], rnn_states_critic.shape[3]))
        batch_masks = np.zeros((batch_size, n_agents, 1))
        
        # Fill batch tensors
        batch_idx = 0
        env_comb_mapping = []  # Track which batch index corresponds to which (env, combination)
        
        for env_idx in range(n_envs):
            shared_obs = obs[env_idx, 0]  # Use first agent's obs as shared obs
            env_rnn_critic = rnn_states_critic[env_idx]
            env_masks = masks[env_idx]
            env_hidden_state = world_model_hidden_states[env_idx].contiguous()
            
            for comb_idx in range(n_combinations):
                joint_action = all_joint_actions[env_idx, comb_idx]
                
                batch_states[batch_idx] = shared_obs
                batch_actions[batch_idx] = joint_action.flatten()
                batch_hidden_states[batch_idx] = env_hidden_state
                batch_rnn_states_critic[batch_idx] = env_rnn_critic
                batch_masks[batch_idx] = env_masks
                
                env_comb_mapping.append((env_idx, comb_idx))
                batch_idx += 1
        
        # Batch world model prediction
        batch_predicted_rewards, batch_predicted_masked_values, batch_new_hidden_states, batch_predicted_dones = self._batch_world_model_prediction(
            batch_states, batch_actions, batch_hidden_states, batch_rnn_states_critic, batch_masks
        )
        
        # Reshape results back to [n_envs, n_combinations]
        scores = np.zeros((n_envs, n_combinations))
        new_hidden_states = torch.zeros((n_envs, n_combinations, *world_model_hidden_states.shape[1:]), device=self.device).contiguous()
        
        for batch_idx, (env_idx, comb_idx) in enumerate(env_comb_mapping):
            reward = float(batch_predicted_rewards[batch_idx])  # Ensure scalar
            masked_value = float(batch_predicted_masked_values[batch_idx])  # This is now E[(1-done) * V(s')]

            # Apply proper Bellman equation: Q(s,a) ≈ reward + γ * E[(1-done) * V(s')]
            gamma = getattr(self.all_args, 'gamma', 0.99)  # Discount factor

            # Q-value estimation using pre-computed masked value
            q_value = reward + gamma * masked_value
            
            # DIAGNOSTIC: Print score components for debugging
            # if env_idx == 0 and comb_idx < 3:  # First few combinations of first env
            #     print(f"   Combination {comb_idx}: reward={reward:.4f}, value={value:.4f}, done_prob={done:.4f}, done_binary={done_binary:.0f}, q_value={q_value:.4f}")
            
            # Use Q-value for action selection (this is the correct approach)
            scores[env_idx, comb_idx] = q_value
            new_hidden_states[env_idx, comb_idx] = batch_new_hidden_states[batch_idx].contiguous()
        
        return scores, new_hidden_states

    def _batch_world_model_prediction(self, batch_states, batch_actions, batch_hidden_states, batch_rnn_states_critic, batch_masks):
        """
        Batch world model prediction and value estimation.

        ENHANCED: Now supports stochastic world models with proper expectation computation.
        For stochastic models, computes E[r] and E[(1-done) * V(s')] correctly.

        Args:
            batch_states: [batch_size, obs_dim]
            batch_actions: [batch_size, n_agents * action_dim]
            batch_hidden_states: [batch_size, num_layers, 1, hidden_dim]
            batch_rnn_states_critic: [batch_size, n_agents, recurrent_N, hidden_size]
            batch_masks: [batch_size, n_agents, 1]

        Returns:
            predicted_rewards: [batch_size] - E[r] (deterministic)
            predicted_masked_values: [batch_size] - E[(1-done) * V(s')] (proper expectation)
            new_hidden_states: [batch_size, num_layers, 1, hidden_dim]
            predicted_dones: [batch_size] - E[done] across samples
        """
        batch_size = batch_states.shape[0]
        
        # Check if using stochastic world model
        world_model = self.trainer.world_model_adapter.world_model
        is_stochastic = hasattr(world_model, 'stochastic_dim')
        
        # Get number of samples for stochastic models
        if is_stochastic:
            num_samples = getattr(self.all_args, 'world_model_eval_num_samples', 5)  # Default 5 samples
            if hasattr(self.trainer.world_model_adapter, 'num_samples_inference'):
                num_samples = self.trainer.world_model_adapter.num_samples_inference
        else:
            num_samples = 1
        
        # Normalize observations if enabled before passing to world model
        normalized_batch_states = batch_states.copy()
        if (hasattr(self.trainer, 'world_model_adapter') and 
            hasattr(self.trainer.world_model_adapter, 'normalize_obs') and
            self.trainer.world_model_adapter.normalize_obs):
            # Use the world model adapter's normalization
            normalized_batch_states = self.trainer.world_model_adapter.normalize_observation(normalized_batch_states)
        elif (hasattr(self, 'world_model_buffer') and 
              hasattr(self.world_model_buffer, 'normalize_obs') and
              self.world_model_buffer.normalize_obs):
            # Use the replay buffer's normalization
            normalized_batch_states = self.world_model_buffer.normalize_observation(normalized_batch_states)
        
        # Convert to tensors
        state_tensor = torch.FloatTensor(normalized_batch_states).unsqueeze(1).to(self.device).contiguous()  # [batch_size, 1, obs_dim]
        action_tensor = torch.FloatTensor(batch_actions).unsqueeze(1).to(self.device).contiguous()  # [batch_size, 1, action_dim]
        
        # Reshape hidden states for batch processing
        # batch_hidden_states is already [batch_size, num_layers, 1, hidden_dim]
        # We need to transpose it to [num_layers, batch_size, hidden_dim] for GRU
        hidden_reshaped = batch_hidden_states.transpose(0, 1).squeeze(2).contiguous()  # [num_layers, batch_size, hidden_dim]
        
        try:
            # Batch world model prediction
            world_model.eval()
            with torch.no_grad():
                if is_stochastic:
                    # STOCHASTIC: Sample multiple outcomes
                    predictions = world_model(
                        state_tensor, action_tensor, hidden=hidden_reshaped, num_samples=num_samples
                    )
                    
                    # Handle multiple samples: [num_samples, batch_size, ...] format
                    # Average across samples for final prediction
                    predicted_rewards, predicted_masked_values, predicted_dones = self._process_stochastic_predictions(
                        predictions, batch_states, batch_actions, batch_rnn_states_critic, batch_masks, num_samples
                    )
                    
                else:
                    # DETERMINISTIC: Single prediction (backward compatibility)
                    predictions = world_model(
                        state_tensor, action_tensor, hidden=hidden_reshaped
                    )
                    
                    # Handle single prediction
                    predicted_rewards, predicted_masked_values, predicted_dones = self._process_deterministic_predictions(
                        predictions, batch_states, batch_actions, batch_rnn_states_critic, batch_masks
                    )
                
                # CRITICAL FIX: Denormalize rewards for policy use (applies to both stochastic and deterministic)
                # Try different sources of reward denormalization
                if hasattr(world_model, 'reward_norm') and world_model.reward_norm is not None:
                    predicted_rewards_tensor = torch.FloatTensor(predicted_rewards).to(self.device)
                    predicted_rewards_denormalized = world_model.denormalize_rewards(predicted_rewards_tensor)
                    predicted_rewards = predicted_rewards_denormalized.cpu().numpy()
                elif (hasattr(self.trainer, 'world_model_adapter') and 
                      hasattr(self.trainer.world_model_adapter, 'normalize_rewards') and
                      hasattr(self.trainer.world_model_adapter, 'denormalize_reward') and
                      self.trainer.world_model_adapter.normalize_rewards):
                    # Use the world model adapter's reward denormalization
                    predicted_rewards = self.trainer.world_model_adapter.denormalize_reward(predicted_rewards)
                elif (hasattr(self, 'world_model_buffer') and 
                      hasattr(self.world_model_buffer, 'normalize_rewards') and
                      hasattr(self.world_model_buffer, 'denormalize_reward') and
                      self.world_model_buffer.normalize_rewards):
                    # Use the replay buffer's reward denormalization
                    predicted_rewards = self.world_model_buffer.denormalize_reward(predicted_rewards)
                
                # Extract new hidden states (same format for both types)
                new_hidden_states = predictions['hidden']  # [num_layers, batch_size, hidden_dim]
                new_hidden_states = new_hidden_states.transpose(0, 1).unsqueeze(2).contiguous()  # [batch_size, num_layers, 1, hidden_dim]
            
        except Exception as e:
            print(f"Batch world model evaluation failed: {e}")
            predicted_rewards = np.zeros(batch_size)
            predicted_masked_values = np.zeros(batch_size)
            predicted_dones = np.zeros(batch_size)
            new_hidden_states = batch_hidden_states.clone()
        
        return predicted_rewards, predicted_masked_values, new_hidden_states, predicted_dones
    
    def _process_stochastic_predictions(self, predictions, batch_states, batch_actions, batch_rnn_states_critic, batch_masks, num_samples):
        """
        Process predictions from stochastic world model with multiple samples.
        Computes E[r] and E[(1-done) * V(s')] for proper Q-value estimation.

        Args:
            predictions: Dictionary with [num_samples, batch_size, ...] tensors
            batch_states: [batch_size, obs_dim]
            batch_actions: [batch_size, n_agents * action_dim]
            batch_rnn_states_critic: [batch_size, n_agents, recurrent_N, hidden_size]
            batch_masks: [batch_size, n_agents, 1]
            num_samples: Number of samples

        Returns:
            averaged_rewards: [batch_size] - E[r] (deterministic for reward model)
            averaged_masked_values: [batch_size] - E[(1-done) * V(s')] (proper expectation)
            averaged_dones: [batch_size] - E[done] across samples
        """
        batch_size = batch_states.shape[0]
        
        # Initialize accumulators
        # Note: rewards are handled separately as they should be deterministic
        
        # For deterministic reward model: use the model's direct prediction (not sampled)
        # The reward model outputs a fixed expected reward, not a distribution to sample from
        averaged_rewards = np.zeros(batch_size)
        if 'rewards' in predictions:
            try:
                # For deterministic reward model, use the prediction directly (not sampled)
                if num_samples == 1:
                    # Single sample case - use directly
                    rewards_tensor = predictions['rewards'].squeeze()
                else:
                    # Multiple samples case - all predictions should be the same for deterministic model
                    # Use the first one since deterministic model outputs same value
                    rewards_tensor = predictions['rewards'][0].squeeze()

                if hasattr(rewards_tensor, 'cpu'):  # PyTorch tensor
                    rewards_tensor = rewards_tensor.cpu().numpy()
                else:  # Already numpy array
                    rewards_tensor = rewards_tensor

                if rewards_tensor.ndim == 0:  # Single value
                    averaged_rewards[0] = rewards_tensor.item()
                else:
                    averaged_rewards[:len(rewards_tensor)] = rewards_tensor
            except Exception as e:
                print(f"Error processing deterministic rewards: {e}")
                print(f"rewards type: {type(predictions['rewards'])}, shape: {predictions['rewards'].shape if hasattr(predictions['rewards'], 'shape') else 'no shape'}")

        # Process dones and values by computing E[(1-done) * V(s')] properly
        # Initialize accumulators for masked values (not separate values and dones)
        total_masked_values = np.zeros(batch_size)
        total_dones = np.zeros(batch_size)  # Keep for separate done probability if needed

        # Process each sample for values and dones
        for sample_idx in range(num_samples):
            # Extract dones for this sample
            sample_dones = np.zeros(batch_size)
            if 'dones' in predictions:
                try:
                    dones_tensor = predictions['dones'][sample_idx].squeeze()  # [batch_size]
                    if hasattr(dones_tensor, 'cpu'):  # PyTorch tensor
                        dones_tensor = dones_tensor.cpu().numpy()
                    else:  # Already numpy array
                        dones_tensor = dones_tensor
                    if dones_tensor.ndim == 0:  # Single value
                        sample_dones[0] = dones_tensor.item()
                    else:
                        sample_dones[:len(dones_tensor)] = dones_tensor
                except Exception as e:
                    print(f"Error processing dones for sample {sample_idx}: {e}")

            # Evaluate values for this sample's next states
            sample_values = np.zeros(batch_size)
            if 'next_states' in predictions:
                try:
                    next_states_sample = predictions['next_states'][sample_idx].squeeze(1)  # [batch_size, obs_dim]
                    
                    # Convert to numpy if needed
                    if hasattr(next_states_sample, 'cpu'):
                        next_states_sample = next_states_sample.cpu().numpy()
                    
                    # Denormalize next states ONLY for critic evaluation
                    # (critic expects denormalized observations)
                    denormalized_next_states_sample = next_states_sample.copy()
                    if (hasattr(self.trainer, 'world_model_adapter') and 
                        hasattr(self.trainer.world_model_adapter, 'normalize_obs') and
                        self.trainer.world_model_adapter.normalize_obs):
                        # Use the world model adapter's denormalization
                        denormalized_next_states_sample = self.trainer.world_model_adapter.denormalize_observation(denormalized_next_states_sample)
                    elif (hasattr(self, 'world_model_buffer') and 
                          hasattr(self.world_model_buffer, 'normalize_obs') and
                          self.world_model_buffer.normalize_obs):
                        # Use the replay buffer's denormalization
                        denormalized_next_states_sample = self.world_model_buffer.denormalize_observation(denormalized_next_states_sample)

                    # Batch critic evaluation with denormalized states (critic expects raw observations)
                    sample_values = self._batch_critic_evaluation(
                        batch_states, batch_actions, denormalized_next_states_sample, batch_rnn_states_critic, batch_masks
                    )

                    # Denormalize values if needed
                    if hasattr(self.trainer, 'value_normalizer') and self.trainer.value_normalizer is not None:
                        values_tensor = torch.FloatTensor(sample_values).unsqueeze(-1).to(self.device)
                        denormalized_values = self.trainer.value_normalizer.denormalize(values_tensor)
                        sample_values = denormalized_values.flatten()
                except Exception as e:
                    print(f"Error processing next_states for sample {sample_idx}: {e}")

            # Compute masked value for this sample: (1-done) * V(s')
            # This ensures we get E[(1-done) * V(s')] not E[V(s')] * E[(1-done)]
            sample_masks = 1.0 - sample_dones  # Convert done probability to continuation mask
            sample_masked_values = sample_values * sample_masks

            # Accumulate across samples
            total_masked_values += sample_masked_values
            total_dones += sample_dones

        # Average across samples: E[(1-done) * V(s')]
        averaged_masked_values = total_masked_values / num_samples
        averaged_dones = total_dones / num_samples
        
        return averaged_rewards, averaged_masked_values, averaged_dones
    
    def _process_deterministic_predictions(self, predictions, batch_states, batch_actions, batch_rnn_states_critic, batch_masks):
        """
        Process predictions from deterministic world model (backward compatibility).

        Args:
            predictions: Dictionary with [batch_size, ...] tensors
            batch_states: [batch_size, obs_dim]
            batch_actions: [batch_size, n_agents * action_dim]
            batch_rnn_states_critic: [batch_size, n_agents, recurrent_N, hidden_size]
            batch_masks: [batch_size, n_agents, 1]

        Returns:
            predicted_rewards: [batch_size] - E[r]
            predicted_masked_values: [batch_size] - E[(1-done) * V(s')]
            predicted_dones: [batch_size] - E[done]
        """
        batch_size = batch_states.shape[0]
        
        # Extract predictions (original deterministic logic)
        predicted_rewards = np.zeros(batch_size)
        predicted_dones = np.zeros(batch_size)
        
        if 'rewards' in predictions:
            rewards_tensor = predictions['rewards'].squeeze()  # [batch_size] global rewards
            if hasattr(rewards_tensor, 'cpu'):  # PyTorch tensor
                rewards_tensor = rewards_tensor.cpu().numpy()
            else:  # Already numpy array
                rewards_tensor = rewards_tensor
            if rewards_tensor.ndim == 0:  # Single value
                predicted_rewards[0] = rewards_tensor.item()
            else:  # [batch_size] - one global reward per sample
                predicted_rewards[:len(rewards_tensor)] = rewards_tensor
                
        if 'dones' in predictions:
            dones_tensor = predictions['dones'].squeeze()  # [batch_size] done flags
            if hasattr(dones_tensor, 'cpu'):  # PyTorch tensor
                dones_tensor = dones_tensor.cpu().numpy()
            else:  # Already numpy array
                dones_tensor = dones_tensor
            if dones_tensor.ndim == 0:  # Single value
                predicted_dones[0] = dones_tensor.item()
            else:  # [batch_size] - one done flag per sample
                predicted_dones[:len(dones_tensor)] = dones_tensor
        
        # Batch value estimation for predicted next states
        predicted_masked_values = np.zeros(batch_size)
        if 'next_states' in predictions:
            next_states = predictions['next_states'].squeeze(1)  # [batch_size, obs_dim]
            
            # Convert to numpy if needed
            if hasattr(next_states, 'cpu'):
                next_states = next_states.cpu().numpy()
            
            # Denormalize next states ONLY for critic evaluation 
            # (critic expects denormalized observations)
            denormalized_next_states = next_states.copy()
            if (hasattr(self.trainer, 'world_model_adapter') and 
                hasattr(self.trainer.world_model_adapter, 'normalize_obs') and
                self.trainer.world_model_adapter.normalize_obs):
                # Use the world model adapter's denormalization
                denormalized_next_states = self.trainer.world_model_adapter.denormalize_observation(denormalized_next_states)
            elif (hasattr(self, 'world_model_buffer') and 
                  hasattr(self.world_model_buffer, 'normalize_obs') and
                  self.world_model_buffer.normalize_obs):
                # Use the replay buffer's denormalization
                denormalized_next_states = self.world_model_buffer.denormalize_observation(denormalized_next_states)

            # Batch critic evaluation with denormalized states (critic expects raw observations)
            predicted_values = self._batch_critic_evaluation(
                batch_states, batch_actions, denormalized_next_states, batch_rnn_states_critic, batch_masks
            )

            # CRITICAL FIX: Denormalize values if value normalization is used
            if hasattr(self.trainer, 'value_normalizer') and self.trainer.value_normalizer is not None:
                # Convert to tensor with correct shape for denormalization
                # ValueNorm expects shape [batch_size, 1] not [batch_size]
                values_tensor = torch.FloatTensor(predicted_values).unsqueeze(-1).to(self.device)  # [batch_size, 1]
                denormalized_values = self.trainer.value_normalizer.denormalize(values_tensor)
                predicted_values = denormalized_values.flatten()

            # Compute masked values: (1-done) * V(s')
            masks = 1.0 - predicted_dones  # Convert done probability to continuation mask
            predicted_masked_values = predicted_values * masks

        return predicted_rewards, predicted_masked_values, predicted_dones

    def _batch_critic_evaluation(self, current_states, actions, next_states, rnn_states_critic, masks):
        """
        Batch evaluate centralized critic values for predicted next states.
        
        IMPORTANT: This is a centralized value function V(s), NOT a Q-function Q(s,a).
        - Only evaluates the next states, no actions needed
        - Uses existing RNN states for temporal context
        
        Args:
            current_states: [batch_size, obs_dim] - unused (kept for interface compatibility)
            actions: [batch_size, n_agents * action_dim] - unused (value function doesn't need actions)
            next_states: [batch_size, obs_dim] - the centralized states to evaluate V(s')
            rnn_states_critic: [batch_size, n_agents, recurrent_N, hidden_size] - temporal context
            masks: [batch_size, n_agents, 1] - validity masks
            
        Returns:
            predicted_values: [batch_size] - V(s') for each next state
        """
        batch_size = next_states.shape[0]
        n_agents = rnn_states_critic.shape[1]
        
        try:
            self.trainer.prep_rollout()
            
            with torch.no_grad():
                # For centralized critic, we need to properly handle the RNN state progression
                # The critic RNN states should be updated to reflect the temporal transition
                
                # Step 1: Update critic RNN states by stepping through current observations
                # Use the first agent's RNN states since centralized critic should be shared
                current_critic_rnn = rnn_states_critic[:, 0, :, :]  # [batch_size, recurrent_N, hidden_size]
                current_masks_flat = masks[:, 0, :]  # [batch_size, 1]
                
                # Get updated critic RNN states by running get_actions on current states
                _, _, _, _, next_critic_rnn_states = self.trainer.policy.get_actions(
                    current_states,  # [batch_size, obs_dim] - centralized current states
                    current_states,  # shared obs (same as obs for centralized)
                    np.zeros_like(current_critic_rnn),  # dummy actor RNN states
                    current_critic_rnn,  # [batch_size, recurrent_N, hidden_size] - critic RNN states
                    current_masks_flat,  # [batch_size, 1] - masks
                    deterministic=True
                )
                
                # Step 2: Evaluate V(s') using the updated critic RNN states
                next_values = self.trainer.policy.get_values(
                    next_states,  # [batch_size, obs_dim] - centralized next states
                    _t2n(next_critic_rnn_states),  # [batch_size, recurrent_N, hidden_size] - updated critic RNN states
                    current_masks_flat  # [batch_size, 1] - masks
                )
                
                predicted_values = _t2n(next_values).flatten()  # [batch_size]
                
                # Ensure predicted_values is 1D with correct size
                if predicted_values.ndim != 1 or len(predicted_values) != batch_size:
                    predicted_values = predicted_values.flatten()[:batch_size]
                
        except Exception as e:
            print(f"Batch critic evaluation failed: {e}")
            predicted_values = np.zeros(batch_size)
        
        return predicted_values

    def _update_rnn_states_with_actions(self, obs, actions, rnn_states, rnn_states_critic, masks):
        """
        Update RNN states by running selected actions through the policy.
        
        Args:
            obs: observations [n_envs, n_agents, obs_dim]
            actions: selected actions [n_envs, n_agents, action_dim]
            rnn_states: current RNN states [n_envs, n_agents, recurrent_N, hidden_size]
            masks: masks [n_envs, n_agents, 1]
            
        Returns:
            new_rnn_states: updated RNN states
        """
        self.trainer.prep_rollout()
        
        # Flatten inputs
        obs_flat = np.concatenate(obs)
        shared_obs_flat = np.concatenate(obs)
        actions_flat = np.concatenate(actions)
        rnn_states_flat = np.concatenate(rnn_states)
        rnn_states_critic_flat = np.concatenate(rnn_states_critic)
        masks_flat = np.concatenate(masks)
        
        # Run policy with the selected actions to get updated RNN states
        # Since we already have the actions, we need to manually step through the actor network
        # This is a simplified approach - you might need to adjust based on your actor implementation
        
        # Get new RNN states by running the actor network
        with torch.no_grad():
            _,_,_, rnn_states, rnn_states_critic = self.trainer.policy.get_actions(
                shared_obs_flat, obs_flat, rnn_states_flat, rnn_states_critic_flat, masks_flat
            )
        
        # Reshape back - use the correct number of environments
        n_envs = obs.shape[0]  # Get actual number of environments from input
        new_rnn_states = np.array(np.split(_t2n(rnn_states), n_envs))
        new_rnn_states_critic = np.array(np.split(_t2n(rnn_states_critic), n_envs))
        
        return new_rnn_states, new_rnn_states_critic

    @torch.no_grad()
    def render(self):        
        # reset envs and init rnn and mask
        render_env = self.envs

        # init goal
        render_goals = np.zeros(self.all_args.render_episodes)
        for i_episode in range(self.all_args.render_episodes):
            render_obs = render_env.reset()
            render_rnn_states = np.zeros((self.n_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
            render_masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)

            if self.all_args.save_gifs:        
                frames = []
                image = self.envs.envs[0].env.unwrapped.observation()[0]["frame"]
                frames.append(image)

            render_dones = False
            while not np.any(render_dones):
                self.trainer.prep_rollout()
                render_actions, render_rnn_states = self.trainer.policy.act(
                    np.concatenate(render_obs),
                    np.concatenate(render_rnn_states),
                    np.concatenate(render_masks),
                    deterministic=True
                )

                # [n_envs*n_agents, ...] -> [n_envs, n_agents, ...]
                render_actions = np.array(np.split(_t2n(render_actions), self.n_rollout_threads))
                render_rnn_states = np.array(np.split(_t2n(render_rnn_states), self.n_rollout_threads))

                render_actions_env = [render_actions[idx, :, 0] for idx in range(self.n_rollout_threads)]

                # step
                render_obs, render_rewards, render_dones, render_infos = render_env.step(render_actions_env)

                # append frame
                if self.all_args.save_gifs:        
                    image = render_infos[0]["frame"]
                    frames.append(image)
            
            # print goal
            render_goals[i_episode] = render_rewards[0, 0]
            print("goal in episode {}: {}".format(i_episode, render_rewards[0, 0]))

            # save gif
            if self.all_args.save_gifs:
                imageio.mimsave(
                    uri="{}/episode{}.gif".format(str(self.gif_dir), i_episode),
                    ims=frames,
                    format="GIF",
                    duration=self.all_args.ifi,
                )
        
        print("expected goal: {}".format(np.mean(render_goals)))

    def _collect_diagnostic_data(self, eval_obs, best_joint_actions, eval_rnn_states_critic, eval_masks, world_model_hidden_states):
        """
        Collect world model predictions to compare with reality later.
        
        Args:
            eval_obs: Current observations [n_envs, n_agents, obs_dim]
            best_joint_actions: Selected actions [n_envs, n_agents, action_dim]
            eval_rnn_states_critic: Critic RNN states
            eval_masks: Masks
            world_model_hidden_states: World model hidden states
        """
        try:
            # Only collect diagnostic data for first environment to avoid overhead
            env_idx = 0
            if env_idx >= eval_obs.shape[0]:
                return
                
            current_obs = eval_obs[env_idx, 0]  # Shared observation (first agent)
            joint_action = best_joint_actions[env_idx]  # [n_agents, action_dim]
            hidden_state = world_model_hidden_states[env_idx]  # [num_layers, 1, hidden_dim]
            rnn_states_critic = eval_rnn_states_critic[env_idx]  # [n_agents, recurrent_N, hidden_size]
            masks = eval_masks[env_idx]  # [n_agents, 1]
            
            # Normalize observation if enabled before passing to world model
            normalized_current_obs = current_obs.copy()
            if (hasattr(self.trainer, 'world_model_adapter') and 
                hasattr(self.trainer.world_model_adapter, 'normalize_obs') and
                self.trainer.world_model_adapter.normalize_obs):
                # Use the world model adapter's normalization
                normalized_current_obs = self.trainer.world_model_adapter.normalize_observation(normalized_current_obs)
            elif (hasattr(self, 'world_model_buffer') and 
                  hasattr(self.world_model_buffer, 'normalize_obs') and
                  self.world_model_buffer.normalize_obs):
                # Use the replay buffer's normalization
                normalized_current_obs = self.world_model_buffer.normalize_observation(normalized_current_obs)
            
            # Get world model predictions
            state_tensor = torch.FloatTensor(normalized_current_obs).unsqueeze(0).unsqueeze(0).to(self.device)  # [1, 1, obs_dim]
            action_tensor = torch.FloatTensor(joint_action.flatten()).unsqueeze(0).unsqueeze(0).to(self.device)  # [1, 1, n_agents*action_dim]
            
            world_model = self.trainer.world_model_adapter.world_model
            world_model.eval()
            
            with torch.no_grad():
                # Check if stochastic model and get single sample for diagnostics
                is_stochastic = hasattr(world_model, 'stochastic_dim')
                if is_stochastic:
                    predictions = world_model(
                        state_tensor, action_tensor, hidden=hidden_state, num_samples=1
                    )
                    # Extract single sample for diagnostic comparison
                    for key in ['next_states', 'rewards', 'dones']:
                        if key in predictions and predictions[key].ndim > 3:  # Has sample dimension
                            predictions[key] = predictions[key][0]  # Take first sample
                else:
                    predictions = world_model(
                        state_tensor, action_tensor, hidden=hidden_state
                    )
            
            # Store predictions for later comparison
            self.diagnostic_data['step_count'] += 1
            # Handle tensor conversion safely
            next_states_tensor = predictions['next_states']
            if hasattr(next_states_tensor, 'cpu'):
                predicted_next_obs = next_states_tensor.cpu().numpy().squeeze()
            else:
                predicted_next_obs = next_states_tensor.squeeze()
            
            # Denormalize predicted next observation for comparison with actual observation
            if (hasattr(self.trainer, 'world_model_adapter') and 
                hasattr(self.trainer.world_model_adapter, 'normalize_obs') and
                self.trainer.world_model_adapter.normalize_obs):
                # Use the world model adapter's denormalization
                predicted_next_obs = self.trainer.world_model_adapter.denormalize_observation(predicted_next_obs)
            elif (hasattr(self, 'world_model_buffer') and 
                  hasattr(self.world_model_buffer, 'normalize_obs') and
                  self.world_model_buffer.normalize_obs):
                # Use the replay buffer's denormalization
                predicted_next_obs = self.world_model_buffer.denormalize_observation(predicted_next_obs)
                
            rewards_tensor = predictions.get('rewards', torch.tensor(0.0))
            if hasattr(rewards_tensor, 'cpu'):
                predicted_reward = rewards_tensor.cpu().numpy().item()
            else:
                predicted_reward = rewards_tensor.item()
            
            # Denormalize predicted reward for comparison with actual reward
            if hasattr(world_model, 'reward_norm') and world_model.reward_norm is not None:
                predicted_reward_tensor = torch.FloatTensor([predicted_reward]).to(self.device)
                predicted_reward_denormalized = world_model.denormalize_rewards(predicted_reward_tensor)
                predicted_reward = predicted_reward_denormalized.cpu().numpy().item()
            elif (hasattr(self.trainer, 'world_model_adapter') and 
                  hasattr(self.trainer.world_model_adapter, 'normalize_rewards') and
                  hasattr(self.trainer.world_model_adapter, 'denormalize_reward') and
                  self.trainer.world_model_adapter.normalize_rewards):
                # Use the world model adapter's reward denormalization
                predicted_reward = self.trainer.world_model_adapter.denormalize_reward(np.array([predicted_reward]))[0]
            elif (hasattr(self, 'world_model_buffer') and 
                  hasattr(self.world_model_buffer, 'normalize_rewards') and
                  hasattr(self.world_model_buffer, 'denormalize_reward') and
                  self.world_model_buffer.normalize_rewards):
                # Use the replay buffer's reward denormalization
                predicted_reward = self.world_model_buffer.denormalize_reward(np.array([predicted_reward]))[0]
                
            step_data = {
                'current_obs': current_obs.copy(),
                'joint_action': joint_action.copy(),
                'predicted_next_obs': predicted_next_obs,
                'predicted_reward': predicted_reward,
                'rnn_states_critic': rnn_states_critic.copy(),
                'masks': masks.copy()
            }
            
            # Store for later comparison
            if not hasattr(self, '_temp_predictions'):
                self._temp_predictions = []
            self._temp_predictions.append(step_data)
            
        except Exception as e:
            print(f"Diagnostic collection failed: {e}")

    def _update_diagnostic_data_with_reality(self, eval_obs_old, eval_obs_new, eval_rewards, eval_dones, best_joint_actions, eval_rnn_states_critic, eval_masks):
        """
        Update diagnostic data with actual environment results.
        
        Args:
            eval_obs_old: Previous observations [n_envs, n_agents, obs_dim]  
            eval_obs_new: New observations [n_envs, n_agents, obs_dim]
            eval_rewards: Actual rewards [n_envs, n_agents, 1]
            eval_dones: Done flags [n_envs, n_agents, 1] or [n_envs, n_agents]
            best_joint_actions: Actions taken [n_envs, n_agents, action_dim]
            eval_rnn_states_critic: Critic RNN states
            eval_masks: Masks
        """
        try:
            if not hasattr(self, '_temp_predictions') or len(self._temp_predictions) == 0:
                return
                
            # Get the most recent prediction
            step_data = self._temp_predictions.pop(0)
            
            # Only analyze first environment
            env_idx = 0
            if env_idx >= eval_obs_new.shape[0]:
                return
                
            # Actual results
            actual_next_obs = eval_obs_new[env_idx, 0]  # Shared observation (first agent)
            actual_reward = float(eval_rewards[env_idx].sum())  # Global reward (sum across agents)
            
            # Get actual done flag (handle different shapes)
            if len(eval_dones.shape) == 3:  # [n_envs, n_agents, 1]
                actual_done = float(eval_dones[env_idx].any())  # Episode done if any agent is done
            else:  # [n_envs, n_agents]
                actual_done = float(eval_dones[env_idx].any())
            
            # World model prediction errors
            predicted_next_obs = step_data['predicted_next_obs']
            predicted_reward = step_data['predicted_reward']
            
            # Calculate errors with validation
            obs_error = np.mean(np.abs(predicted_next_obs - actual_next_obs))
            if not np.isfinite(obs_error):
                obs_error = 0.0  # Fallback for invalid values
                
            reward_error = abs(predicted_reward - actual_reward)
            if not np.isfinite(reward_error):
                reward_error = 0.0  # Fallback for invalid values
            
            # PROPER Value function test: TD error (Bellman equation consistency)
            self.trainer.prep_rollout()
            with torch.no_grad():
                # Get V(s) - current state valueq
                current_value_raw = self.trainer.policy.get_values(
                    step_data['current_obs'][np.newaxis, :],  # [1, obs_dim]
                    step_data['rnn_states_critic'][0:1],  # [1, recurrent_N, hidden_size] (first agent)
                    step_data['masks'][0:1]  # [1, 1]
                )
                current_value_raw = _t2n(current_value_raw).item()
                
                # Get V(s') - actual next state value
                next_value_raw = self.trainer.policy.get_values(
                    actual_next_obs[np.newaxis, :],  # [1, obs_dim]
                    step_data['rnn_states_critic'][0:1],  # [1, recurrent_N, hidden_size] (first agent)
                    step_data['masks'][0:1]  # [1, 1]
                )
                next_value_raw = _t2n(next_value_raw).item()
                
                # CRITICAL: Denormalize values for proper TD error calculation
                if hasattr(self.trainer, 'value_normalizer') and self.trainer.value_normalizer is not None:
                    # Correct shape: [1, 1] for ValueNorm
                    current_value = self.trainer.value_normalizer.denormalize(torch.tensor([[current_value_raw]]).to(self.device)).item()
                    next_value = self.trainer.value_normalizer.denormalize(torch.tensor([[next_value_raw]]).to(self.device)).item()
                else:
                    current_value = current_value_raw
                    next_value = next_value_raw
                
                # Bellman equation test: V(s) should ≈ reward + γ * V(s') * (1 - done)
                gamma = self.all_args.gamma  # Discount factor (should match training)
                
                # Use actual done flag to create proper mask (same as in training)
                mask = 1.0 - actual_done  # If done, mask = 0; if continuing, mask = 1
                
                expected_current_value = actual_reward + gamma * next_value * mask
                td_error = abs(current_value - expected_current_value)
                
                # Validate TD error
                if not np.isfinite(td_error):
                    td_error = 0.0  # Fallback for invalid values
                
                # Debug: Show when episode termination affects calculation
                if actual_done > 0:
                    print(f"   🏁 Episode terminated: mask={mask}, next_value zeroed out")
                
                # ADDITIONAL: State prediction impact on value
                predicted_value_raw = self.trainer.policy.get_values(
                    predicted_next_obs[np.newaxis, :],  # [1, obs_dim]
                    step_data['rnn_states_critic'][0:1],  # [1, recurrent_N, hidden_size] (first agent) 
                    step_data['masks'][0:1]  # [1, 1]
                )
                predicted_value_raw = _t2n(predicted_value_raw).item()
                
                # Denormalize predicted value too
                if hasattr(self.trainer, 'value_normalizer') and self.trainer.value_normalizer is not None:
                    # Correct shape: [1, 1] for ValueNorm
                    predicted_value = self.trainer.value_normalizer.denormalize(torch.tensor([[predicted_value_raw]]).to(self.device)).item()
                else:
                    predicted_value = predicted_value_raw
                    
                state_prediction_value_error = abs(predicted_value - next_value)
                if not np.isfinite(state_prediction_value_error):
                    state_prediction_value_error = 0.0  # Fallback for invalid values
            
            # Store both TD error and state prediction impact
            value_error = td_error  # This is the real test of value function accuracy
            
            # Store diagnostic data
            self.diagnostic_data['world_model_errors'].append(obs_error)
            self.diagnostic_data['reward_prediction_errors'].append(reward_error)
            self.diagnostic_data['value_prediction_errors'].append(value_error)
            self.diagnostic_data['actual_rewards'].append(actual_reward)
            self.diagnostic_data['predicted_rewards'].append(predicted_reward)
            self.diagnostic_data['actual_values'].append(current_value)  # Current state value
            self.diagnostic_data['predicted_values'].append(expected_current_value)  # Expected value from Bellman
            
            # Store additional diagnostic for state prediction impact on values
            if 'state_prediction_value_errors' not in self.diagnostic_data:
                self.diagnostic_data['state_prediction_value_errors'] = []
            self.diagnostic_data['state_prediction_value_errors'].append(state_prediction_value_error)
            
        except Exception as e:
            print(f"Diagnostic update failed: {e}")

    def _run_episode_with_mcts_collection(self):
        """
        Run a complete episode using MCTS for action selection and collect data for world model training.
        This replaces the standard MAPPO episode when collecting world model training data.
        """
        if self.world_model_buffer is None:
            print("Warning: No world model buffer available")
            return
            
        if not hasattr(self.trainer, 'world_model_adapter') or self.trainer.world_model_adapter is None:
            print("Warning: No world model adapter available")
            return
            
        # Get the observation normalizer for world model
        obs_normalizer = None
        if (hasattr(self.trainer, 'world_model_adapter') and 
            hasattr(self.trainer.world_model_adapter, 'normalize_obs') and
            self.trainer.world_model_adapter.normalize_obs):
            obs_normalizer = self.trainer.world_model_adapter
        elif (hasattr(self, 'world_model_buffer') and 
              hasattr(self.world_model_buffer, 'normalize_obs') and
              self.world_model_buffer.normalize_obs):
            obs_normalizer = self.world_model_buffer
        
        # Initialize MCTS
        mcts = SimplePolicyMCTS(
            policy=self.trainer.policy,
            world_model=self.trainer.world_model_adapter.world_model,
            num_simulations=getattr(self.all_args, 'mcts_num_simulations', 20),
            max_depth=getattr(self.all_args, 'mcts_max_depth', 3),
            k_children=getattr(self.all_args, 'mcts_k_children', 3),
            c_puct=getattr(self.all_args, 'mcts_c_puct', 1.0),
            device=self.device,
            use_uncertainty_filter=getattr(self.all_args, 'mcts_use_uncertainty', False),
            uncertainty_threshold=getattr(self.all_args, 'mcts_uncertainty_threshold', 0.5),
            value_normalizer=getattr(self.trainer, 'value_normalizer', None),
            obs_normalizer=obs_normalizer
        )
        
        # Get current environment observations from buffer
        # Use the last stored observation which should match the environment format
        current_obs = self.buffer.obs[0].copy()  # Use obs instead of share_obs for consistency
        
        # Initialize RNN states
        rnn_states = np.zeros((self.n_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
        rnn_states_critic = np.zeros((self.n_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
        masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        
        # Initialize world model hidden states for training environments
        world_model_hidden_states = self._initialize_world_model_hidden_states(n_envs=self.n_rollout_threads)
        
        # Start new episodes for world model collection
        self._start_world_model_episode(current_obs)
        
        # Run episode with MCTS action selection
        for step in range(self.episode_length):
            # Use MCTS to select actions for each environment
            n_envs = current_obs.shape[0]
            mcts_actions = np.zeros((n_envs, self.num_agents, 1))
            updated_hidden_states = torch.zeros_like(world_model_hidden_states)
            
            for env_idx in range(n_envs):
                # Extract data for this environment
                env_obs = current_obs[env_idx]     # [n_agents, obs_dim]
                env_rnn_states = rnn_states[env_idx]  
                env_rnn_critic = rnn_states_critic[env_idx]
                env_masks = masks[env_idx]
                env_hidden = world_model_hidden_states[env_idx]
                
                # Run MCTS search  
                best_action, new_hidden = mcts.search(
                    obs=env_obs,
                    rnn_states_actor=env_rnn_states,
                    rnn_states_critic=env_rnn_critic,
                    masks=env_masks,
                    world_model_hidden_states=env_hidden
                )
                
                # Store results
                mcts_actions[env_idx] = best_action[0].reshape(self.num_agents, 1)
                updated_hidden_states[env_idx] = new_hidden
            
            world_model_hidden_states = updated_hidden_states
            
            # Convert to environment actions
            actions_env = [mcts_actions[idx, :, 0].astype(np.int32) for idx in range(self.n_rollout_threads)]
            
            # Step environment with MCTS actions
            obs, rewards, dones, infos = self.envs.step(actions_env)
            
            # Collect data for world model (including next observation)
            self._collect_world_model_step(actions_env, rewards, dones)
            
            # Add next observation to episode (needed for world model training)
            self.world_model_current_episode_obs.append(obs.copy())
            
            # Update current observations and RNN states
            current_obs = obs.copy()
            
            # Update RNN states based on selected actions
            rnn_states, rnn_states_critic = self._update_rnn_states_with_actions(
                current_obs, mcts_actions, rnn_states, rnn_states_critic, masks
            )
            
            # Reset RNN states and masks for done environments
            dones_env = np.all(dones, axis=-1)
            
            # Ensure consistent dimensions for boolean indexing
            n_envs = current_obs.shape[0]  # This should match dones_env.shape[0]
            
            # Reset RNN states for done environments
            if np.any(dones_env):
                rnn_states[dones_env] = np.zeros((np.sum(dones_env), self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
                rnn_states_critic[dones_env] = np.zeros((np.sum(dones_env), self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
            
            # Reset masks for done environments
            masks = np.ones((n_envs, self.num_agents, 1), dtype=np.float32)
            if np.any(dones_env):
                masks[dones_env] = np.zeros((np.sum(dones_env), self.num_agents, 1), dtype=np.float32)
            
            # Reset world model hidden states for done environments
            world_model_hidden_states = self._reset_world_model_hidden_states_for_done_envs(
                world_model_hidden_states, dones_env
            )
        
        # Finish world model episodes
        self._finish_world_model_episode()
        
        print(f"✅ MCTS episode completed. World model buffer now has {len(self.world_model_buffer.episodes)} episodes")

    def _train_world_model(self):
        """
        Train the world model using collected episodes via the adapter.
        """
        if self.world_model_buffer is None or len(self.world_model_buffer.episodes) == 0:
            print("Warning: No episodes available for world model training")
            return {}
            
        if not hasattr(self.trainer, 'world_model_adapter') or self.trainer.world_model_adapter is None:
            print("Warning: No world model adapter available")
            return {}
            
        try:
            # Train the world model using the adapter
            world_model_losses = self.trainer.world_model_adapter.train_world_model_step()
            
            if world_model_losses:
                print(f"🧠 World model training completed:")
                for key, value in world_model_losses.items():
                    if isinstance(value, (int, float)):
                        print(f"   {key}: {value:.6f}")
                        
                return world_model_losses
            else:
                print("🧠 World model training completed (no loss info returned)")
                return {}
                
        except Exception as e:
            print(f"❌ World model training failed: {e}")
            import traceback
            traceback.print_exc()
            return {}

    def _print_diagnostic_summary(self, total_num_steps):
        """
        Print diagnostic summary of world model, reward, and value prediction accuracy.
        """
        try:
            if len(self.diagnostic_data['world_model_errors']) == 0:
                print("🔍 No diagnostic data collected")
                return
                
            # Calculate statistics
            world_model_errors = self.diagnostic_data['world_model_errors']
            reward_errors = self.diagnostic_data['reward_prediction_errors'] 
            value_errors = self.diagnostic_data['value_prediction_errors']
            actual_rewards = self.diagnostic_data['actual_rewards']
            predicted_rewards = self.diagnostic_data['predicted_rewards']
            actual_values = self.diagnostic_data['actual_values']
            predicted_values = self.diagnostic_data['predicted_values']
            
            # Filter out NaN and infinite values
            def filter_valid_data(data_list):
                return [x for x in data_list if np.isfinite(x) and not np.isnan(x)]
            
            world_model_errors = filter_valid_data(world_model_errors)
            reward_errors = filter_valid_data(reward_errors)
            value_errors = filter_valid_data(value_errors)
            actual_rewards = filter_valid_data(actual_rewards)
            predicted_rewards = filter_valid_data(predicted_rewards)
            actual_values = filter_valid_data(actual_values)
            predicted_values = filter_valid_data(predicted_values)
            
            if len(world_model_errors) == 0:
                print(f"\n🔍 DIAGNOSTIC ANALYSIS (Step {total_num_steps}) - No valid data collected")
                return
                
            print(f"\n🔍 DIAGNOSTIC ANALYSIS (Step {total_num_steps}) - {len(world_model_errors)} samples:")
            print("="*60)
            
            # World Model Accuracy
            print(f"🌍 WORLD MODEL ACCURACY:")
            if len(world_model_errors) > 0:
                print(f"   Mean Observation Error: {np.mean(world_model_errors):.6f}")
                print(f"   Std Observation Error:  {np.std(world_model_errors):.6f}")
                print(f"   Max Observation Error:  {np.max(world_model_errors):.6f}")
            else:
                print(f"   No valid observation errors")
            
            # Reward Prediction Accuracy  
            print(f"🎁 REWARD PREDICTION ACCURACY:")
            if len(reward_errors) > 0:
                print(f"   Mean Reward Error: {np.mean(reward_errors):.6f}")
                print(f"   Std Reward Error:  {np.std(reward_errors):.6f}")
            else:
                print(f"   No valid reward errors")
                
            if len(actual_rewards) > 0:
                print(f"   Actual Rewards Range: [{np.min(actual_rewards):.3f}, {np.max(actual_rewards):.3f}]")
            if len(predicted_rewards) > 0:
                print(f"   Predicted Rewards Range: [{np.min(predicted_rewards):.3f}, {np.max(predicted_rewards):.3f}]")
            if len(actual_rewards) > 1:
                try:
                    reward_corr = np.corrcoef(actual_rewards, predicted_rewards)[0, 1]
                    if np.isfinite(reward_corr):
                        print(f"   Correlation: {reward_corr:.4f}")
                    else:
                        print(f"   Correlation: Invalid (NaN/Inf)")
                except Exception as e:
                    print(f"   Correlation: Error calculating ({e})")
            
            # Value Function Accuracy (TD Error - Bellman Equation Test)
            print(f"💰 VALUE FUNCTION ACCURACY (TD Error):")
            if len(value_errors) > 0:
                print(f"   Mean TD Error: {np.mean(value_errors):.6f}")
                print(f"   Std TD Error:  {np.std(value_errors):.6f}")
            else:
                print(f"   No valid TD errors")
                
            if len(actual_values) > 0:
                print(f"   Current V(s) Range: [{np.min(actual_values):.3f}, {np.max(actual_values):.3f}]")
            if len(predicted_values) > 0:
                print(f"   Expected V(s) Range: [{np.min(predicted_values):.3f}, {np.max(predicted_values):.3f}]")
            print(f"   → TD Error tests if V(s) ≈ reward + γ*V(s') (Bellman equation)")
            if len(actual_values) > 1:
                try:
                    value_corr = np.corrcoef(actual_values, predicted_values)[0, 1]
                    if np.isfinite(value_corr):
                        print(f"   Correlation: {value_corr:.4f}")
                    else:
                        print(f"   Correlation: Invalid (NaN/Inf)")
                except Exception as e:
                    print(f"   Correlation: Error calculating ({e})")
                
            # State Prediction Impact on Values
            if 'state_prediction_value_errors' in self.diagnostic_data:
                state_val_errors = self.diagnostic_data['state_prediction_value_errors']
                state_val_errors = filter_valid_data(state_val_errors)
                if len(state_val_errors) > 0:
                    print(f"🎯 STATE PREDICTION IMPACT ON VALUES:")
                    print(f"   Mean Impact: {np.mean(state_val_errors):.6f}")
                    print(f"   → How much world model errors affect value estimates")
                else:
                    print(f"🎯 STATE PREDICTION IMPACT ON VALUES:")
                    print(f"   No valid state prediction impact data")
            
            # Identify the biggest problem
            print(f"\n🎯 BIGGEST ISSUES:")
            if len(world_model_errors) > 0 and len(actual_rewards) > 0 and np.std(actual_rewards) > 0:
                rel_world_model_error = np.mean(world_model_errors) / np.std(actual_rewards)
            else:
                rel_world_model_error = 0.0
                
            if len(reward_errors) > 0 and len(actual_rewards) > 0 and np.std(actual_rewards) > 0:
                rel_reward_error = np.mean(reward_errors) / np.std(actual_rewards)
            else:
                rel_reward_error = 0.0
                
            if len(value_errors) > 0 and len(actual_values) > 0 and np.std(actual_values) > 0:
                rel_value_error = np.mean(value_errors) / np.std(actual_values)
            else:
                rel_value_error = 0.0
            
            errors = []
            if len(world_model_errors) > 0:
                errors.append(("World Model", rel_world_model_error, np.mean(world_model_errors)))
            if len(reward_errors) > 0:
                errors.append(("Reward Prediction", rel_reward_error, np.mean(reward_errors)))
            if len(value_errors) > 0:
                errors.append(("Value Function", rel_value_error, np.mean(value_errors)))
                
            if errors:
                errors.sort(key=lambda x: x[1], reverse=True)
                for i, (name, rel_error, abs_error) in enumerate(errors):
                    print(f"   {i+1}. {name}: {abs_error:.6f} (rel: {rel_error:.3f})")
            else:
                print(f"   No valid error data available")
            
            print("="*60)
            
        except Exception as e:
            print(f"Diagnostic summary failed: {e}")
