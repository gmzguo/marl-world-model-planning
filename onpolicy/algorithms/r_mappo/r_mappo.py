import numpy as np
import torch
import torch.nn as nn
from onpolicy.utils.util import get_gard_norm, huber_loss, mse_loss
from onpolicy.utils.valuenorm import ValueNorm
from onpolicy.algorithms.utils.util import check
from onpolicy.algorithms.world_model.stochastic_mappo_integration import StochasticMAPPOWorldModelAdapter
from onpolicy.algorithms.world_model.deterministic_mappo_integration import DeterministicMAPPOWorldModelAdapter

class R_MAPPO():
    """
    Trainer class for MAPPO to update policies.
    :param args: (argparse.Namespace) arguments containing relevant model, policy, and env information.
    :param policy: (R_MAPPO_Policy) policy to update.
    :param device: (torch.device) specifies the device to run on (cpu/gpu).
    """
    def __init__(self,
                 args,
                 policy,
                 device=torch.device("cpu")):

        self.device = device
        self.tpdv = dict(dtype=torch.float32, device=device)
        self.policy = policy

        self.clip_param = args.clip_param
        self.ppo_epoch = args.ppo_epoch
        self.num_mini_batch = args.num_mini_batch
        self.data_chunk_length = args.data_chunk_length
        self.value_loss_coef = args.value_loss_coef
        self.entropy_coef = args.entropy_coef
        self.max_grad_norm = args.max_grad_norm       
        self.huber_delta = args.huber_delta

        self._use_recurrent_policy = args.use_recurrent_policy
        self._use_naive_recurrent = args.use_naive_recurrent_policy
        self._use_max_grad_norm = args.use_max_grad_norm
        self._use_clipped_value_loss = args.use_clipped_value_loss
        self._use_huber_loss = args.use_huber_loss
        self._use_popart = args.use_popart
        self._use_valuenorm = args.use_valuenorm
        self._use_value_active_masks = args.use_value_active_masks
        self._use_policy_active_masks = args.use_policy_active_masks
        self._use_joint_actions = args.use_joint_actions
        
        assert (self._use_popart and self._use_valuenorm) == False, ("self._use_popart and self._use_valuenorm can not be set True simultaneously")
        
        if self._use_popart:
            self.value_normalizer = self.policy.critic.v_out
        elif self._use_valuenorm:
            self.value_normalizer = ValueNorm(1, device=self.device)
        else:
            self.value_normalizer = None

        # Initialize world model adapter (will be set up later with proper dimensions)
        self.train_world_model = args.train_world_model
        self.world_model_adapter = None

        self._world_model_args = args if hasattr(args, 'train_world_model') and args.train_world_model else None

    def cal_value_loss(self, values, value_preds_batch, return_batch, active_masks_batch):
        """
        Calculate value function loss.
        :param values: (torch.Tensor) value function predictions.
        :param value_preds_batch: (torch.Tensor) "old" value  predictions from data batch (used for value clip loss)
        :param return_batch: (torch.Tensor) reward to go returns.
        :param active_masks_batch: (torch.Tensor) denotes if agent is active or dead at a given timesep.

        :return value_loss: (torch.Tensor) value function loss.
        """
        value_pred_clipped = value_preds_batch + (values - value_preds_batch).clamp(-self.clip_param,
                                                                                        self.clip_param)
        if self._use_popart or self._use_valuenorm:
            self.value_normalizer.update(return_batch)
            error_clipped = self.value_normalizer.normalize(return_batch) - value_pred_clipped
            error_original = self.value_normalizer.normalize(return_batch) - values
        else:
            error_clipped = return_batch - value_pred_clipped
            error_original = return_batch - values

        if self._use_huber_loss:
            value_loss_clipped = huber_loss(error_clipped, self.huber_delta)
            value_loss_original = huber_loss(error_original, self.huber_delta)
        else:
            value_loss_clipped = mse_loss(error_clipped)
            value_loss_original = mse_loss(error_original)

        if self._use_clipped_value_loss:
            value_loss = torch.max(value_loss_original, value_loss_clipped)
        else:
            value_loss = value_loss_original

        if self._use_value_active_masks:
            value_loss = (value_loss * active_masks_batch).sum() / active_masks_batch.sum()
        else:
            value_loss = value_loss.mean()

        return value_loss

    def ppo_update(self, sample, update_actor=True):
        """
        Update actor and critic networks.
        :param sample: (Tuple) contains data batch with which to update networks.
        :update_actor: (bool) whether to update actor network.

        :return value_loss: (torch.Tensor) value function loss.
        :return critic_grad_norm: (torch.Tensor) gradient norm from critic up9date.
        ;return policy_loss: (torch.Tensor) actor(policy) loss value.
        :return dist_entropy: (torch.Tensor) action entropies.
        :return actor_grad_norm: (torch.Tensor) gradient norm from actor update.
        :return imp_weights: (torch.Tensor) importance sampling weights.
        """
        if len(sample) == 14:
            share_obs_batch, obs_batch, rnn_states_batch, rnn_states_critic_batch, actions_batch, \
            value_preds_batch, return_batch, masks_batch, active_masks_batch, old_action_log_probs_batch, \
            adv_targ, available_actions_batch, joint_actions_batch,rewards_batch = sample
        else:
            share_obs_batch, obs_batch, rnn_states_batch, rnn_states_critic_batch, actions_batch, \
            value_preds_batch, return_batch, masks_batch, active_masks_batch, old_action_log_probs_batch, \
            adv_targ, available_actions_batch, joint_actions_batch,rewards_batch,_ = sample

        old_action_log_probs_batch = check(old_action_log_probs_batch).to(**self.tpdv)
        adv_targ = check(adv_targ).to(**self.tpdv)
        value_preds_batch = check(value_preds_batch).to(**self.tpdv)
        return_batch = check(return_batch).to(**self.tpdv)
        active_masks_batch = check(active_masks_batch).to(**self.tpdv)

        # Reshape to do in a single forward pass for all steps
        values, action_log_probs, dist_entropy = self.policy.evaluate_actions(share_obs_batch,
                                                                              obs_batch, 
                                                                              rnn_states_batch, 
                                                                              rnn_states_critic_batch, 
                                                                              actions_batch, 
                                                                              masks_batch, 
                                                                              available_actions_batch,
                                                                              active_masks_batch,data_chunk_length=self.data_chunk_length)
        # actor update
        imp_weights = torch.exp(action_log_probs - old_action_log_probs_batch)

        surr1 = imp_weights * adv_targ
        surr2 = torch.clamp(imp_weights, 1.0 - self.clip_param, 1.0 + self.clip_param) * adv_targ

        if self._use_policy_active_masks:
            policy_action_loss = (-torch.sum(torch.min(surr1, surr2),
                                             dim=-1,
                                             keepdim=True) * active_masks_batch).sum() / active_masks_batch.sum()
        else:
            policy_action_loss = -torch.sum(torch.min(surr1, surr2), dim=-1, keepdim=True).mean()

        policy_loss = policy_action_loss

        self.policy.actor_optimizer.zero_grad()

        if update_actor:
            (policy_loss - dist_entropy * self.entropy_coef).backward()

        if self._use_max_grad_norm:
            actor_grad_norm = nn.utils.clip_grad_norm_(self.policy.actor.parameters(), self.max_grad_norm)
        else:
            actor_grad_norm = get_gard_norm(self.policy.actor.parameters())

        self.policy.actor_optimizer.step()

        # critic update
        value_loss = self.cal_value_loss(values, value_preds_batch, return_batch, active_masks_batch)

        self.policy.critic_optimizer.zero_grad()

        (value_loss * self.value_loss_coef).backward()

        if self._use_max_grad_norm:
            critic_grad_norm = nn.utils.clip_grad_norm_(self.policy.critic.parameters(), self.max_grad_norm)
        else:
            critic_grad_norm = get_gard_norm(self.policy.critic.parameters())

        self.policy.critic_optimizer.step()

        return value_loss, critic_grad_norm, policy_loss, dist_entropy, actor_grad_norm, imp_weights

    def train(self, buffer, update_actor=True):
        """
        Perform a training update using minibatch GD.
        :param buffer: (SharedReplayBuffer) buffer containing training data.
        :param update_actor: (bool) whether to update actor network.

        :return train_info: (dict) contains information regarding training update (e.g. loss, grad norms, etc).
        """
        if self._use_popart or self._use_valuenorm:
            advantages = buffer.returns[:-1] - self.value_normalizer.denormalize(buffer.value_preds[:-1])
        else:
            advantages = buffer.returns[:-1] - buffer.value_preds[:-1]
        advantages_copy = advantages.copy()
        advantages_copy[buffer.active_masks[:-1] == 0.0] = np.nan
        mean_advantages = np.nanmean(advantages_copy)
        std_advantages = np.nanstd(advantages_copy)
        advantages = (advantages - mean_advantages) / (std_advantages + 1e-5)
        

        train_info = {}

        # Initialize MAPPO metrics
        train_info['value_loss'] = 0
        train_info['policy_loss'] = 0
        train_info['dist_entropy'] = 0
        train_info['actor_grad_norm'] = 0
        train_info['critic_grad_norm'] = 0
        train_info['ratio'] = 0
        
        # Initialize world model metrics
        if self.world_model_adapter is not None:
            train_info['world_model_total_loss'] = 0
            train_info['world_model_reconstruction_loss'] = 0
            train_info['world_model_kl_loss'] = 0
            train_info['world_model_reward_loss'] = 0
            train_info['world_model_done_loss'] = 0
            train_info['world_model_training_time'] = 0
            train_info['world_model_skipped'] = 0


        for _ in range(self.ppo_epoch):
            if self._use_recurrent_policy:
                data_generator = buffer.recurrent_generator(advantages, self.num_mini_batch, self.data_chunk_length, use_joint_actions=self._use_joint_actions)
            elif self._use_naive_recurrent:
                data_generator = buffer.naive_recurrent_generator(advantages, self.num_mini_batch)
            else:
                data_generator = buffer.feed_forward_generator(advantages, self.num_mini_batch)

            # world_model_info = {}
            # if self.world_model_adapter is not None and self.world_model_adapter.should_update_world_model():
            #     # Train world model using data from its own replay buffer (populated by football runner)
            #     world_model_losses = self.world_model_adapter.train_world_model_step()
            #     world_model_info.update(world_model_losses)
            #     # Add world model training info
            #     for key, value in world_model_info.items():
            #         if key not in train_info:
            #             train_info[key] = 0
            #         train_info[key] += value

            for sample in data_generator:
                world_model_info = {}
                # World model training before PPO update
                # if self.world_model_adapter is not None and self.world_model_adapter.should_update_world_model():
                #     share_obs_batch, obs_batch, rnn_states_batch, rnn_states_critic_batch, actions_batch, \
                #     value_preds_batch, return_batch, masks_batch, active_masks_batch, old_action_log_probs_batch, \
                #     adv_targ, available_actions_batch, joint_actions_batch,rewards_batch = sample
                #     world_model_losses = self.world_model_adapter.train_world_model_step(
                #         share_obs_batch, joint_actions_batch, rewards_batch, masks_batch, self.data_chunk_length,share_obs_batch.shape[0]//self.data_chunk_length 
                #     )
                #     # Update world model info
                #     for key, value in world_model_losses.items():
                #         if key in train_info:  # Only update metrics we initialized
                #             train_info[key] += value
                

                value_loss, critic_grad_norm, policy_loss, dist_entropy, actor_grad_norm, imp_weights \
                    = self.ppo_update(sample, update_actor)

                train_info['value_loss'] += value_loss.item()
                train_info['policy_loss'] += policy_loss.item()
                train_info['dist_entropy'] += dist_entropy.item()
                train_info['actor_grad_norm'] += actor_grad_norm
                train_info['critic_grad_norm'] += critic_grad_norm
                train_info['ratio'] += imp_weights.mean()
                

        num_updates = self.ppo_epoch * self.num_mini_batch

        # Average MAPPO metrics
        mappo_keys = ['value_loss', 'policy_loss', 'dist_entropy', 'actor_grad_norm', 'critic_grad_norm', 'ratio']
        for k in mappo_keys:
            train_info[k] /= num_updates

        # Average world model metrics
        if self.world_model_adapter is not None:
            # Count how many times world model was actually updated
            wm_updates = num_updates - train_info.get('world_model_skipped', 0)
            if wm_updates > 0:
                wm_keys = [
                    'world_model_total_loss', 'world_model_reconstruction_loss',
                    'world_model_kl_loss', 'world_model_reward_loss',
                    'world_model_done_loss', 'world_model_training_time'
                ]
                for k in wm_keys:
                    if k in train_info:
                        train_info[k] /= wm_updates
        
        # Update world model counter and add statistics
        if self.world_model_adapter is not None:
            self.world_model_adapter.update_counter()
            world_model_stats = self.world_model_adapter.get_world_model_stats()
            train_info.update(world_model_stats)
 
        return train_info

    def prep_training(self):
        self.policy.actor.train()
        self.policy.critic.train()

    def prep_rollout(self):
        self.policy.actor.eval()
        self.policy.critic.eval()
        
    def setup_world_model(self, share_obs_space, act_space, num_agents):
        """
        Setup world model after environment information is available.
        
        Args:
            share_obs_space: Shared observation space
            act_space: Action space
            num_agents: Number of agents
        """
        if self._world_model_args is None:
            return
            
        args = self._world_model_args
        
        # Get dimensions from spaces
        if hasattr(share_obs_space, 'shape'):
            obs_dim = share_obs_space.shape[0]
        elif hasattr(share_obs_space, 'n'):
            obs_dim = share_obs_space.n
        else:
            # Handle list of spaces (multi-agent)
            if isinstance(share_obs_space, list):
                obs_dim = share_obs_space[0].shape[0] if hasattr(share_obs_space[0], 'shape') else share_obs_space[0].n
            else:
                obs_dim = 115  # Default for GRF
                
        if hasattr(act_space, 'n'):
            action_dim = 1  # Discrete action space
        elif hasattr(act_space, 'shape'):
            action_dim = act_space.shape[0]  # Continuous action space
        else:
            # Handle list of spaces (multi-agent)
            if isinstance(act_space, list):
                action_dim = 1 if hasattr(act_space[0], 'n') else act_space[0].shape[0]
            else:
                action_dim = 1  # Default discrete
        
        # Use stochastic world model adapter
        # from onpolicy.algorithms.world_model.stochastic_mappo_integration import StochasticMAPPOWorldModelAdapter
        if self._world_model_args.use_stochastic_world_model:
            self.world_model_adapter = StochasticMAPPOWorldModelAdapter(
                obs_dim=obs_dim,
                action_dim=action_dim,
                num_agents=num_agents,
                hidden_dim=getattr(args, 'world_model_hidden_dim', 256),
                latent_dim=getattr(args, 'world_model_latent_dim', 128),
                stochastic_dim=getattr(args, 'world_model_stochastic_dim', 32),
                num_layers=getattr(args, 'world_model_num_layers', 2),
                learning_rate=getattr(args, 'world_model_lr', 1e-3),
                device=self.device,
                train_world_model=getattr(args, 'train_world_model', True),
                world_model_update_freq=getattr(args, 'world_model_update_freq', 1),
                max_seq_len=getattr(args, 'world_model_max_seq_len', self.data_chunk_length),
                predict_reward=getattr(args, 'world_model_predict_reward', True),
                predict_done=getattr(args, 'world_model_predict_done', True),
                reward_loss_weight=getattr(args, 'world_model_reward_loss_weight', 1.0),
                done_loss_weight=getattr(args, 'world_model_done_loss_weight', 0.1),
                beta=getattr(args, 'world_model_beta', 1.0),
                beta_schedule=getattr(args, 'world_model_beta_schedule', 'constant'),
                beta_max=getattr(args, 'world_model_beta_max', 1.0),
                beta_min=getattr(args, 'world_model_beta_min', 0.0),
                num_samples_inference=getattr(args, 'world_model_num_samples_inference', 10),
                use_reward_norm=getattr(args, 'world_model_use_reward_norm', True),
                reward_norm_beta=getattr(args, 'world_model_reward_norm_beta', 0.99999)
            )
        else:
            
            self.world_model_adapter = DeterministicMAPPOWorldModelAdapter(
                obs_dim=obs_dim,
                action_dim=action_dim,
                num_agents=num_agents,
                hidden_dim=getattr(args, 'world_model_hidden_dim', 256),
                latent_dim=getattr(args, 'world_model_latent_dim', 128),
                num_layers=getattr(args, 'world_model_num_layers', 2),
                learning_rate=getattr(args, 'world_model_lr', 1e-3),
                device=self.device,
                train_world_model=getattr(args, 'train_world_model', True),
                world_model_update_freq=getattr(args, 'world_model_update_freq', 1),
                max_seq_len=getattr(args, 'world_model_max_seq_len', self.data_chunk_length),
                predict_reward=getattr(args, 'world_model_predict_reward', True),
                predict_done=getattr(args, 'world_model_predict_done', True),
                reward_loss_weight=getattr(args, 'world_model_reward_loss_weight', 1.0),
                done_loss_weight=getattr(args, 'world_model_done_loss_weight', 0.1),
                dropout=getattr(args, 'world_model_dropout', 0.1)
            )

        model_type = "Stochastic" if args.use_stochastic_world_model else "Deterministic"
        print(f"🌍 {model_type} World Model initialized: obs_dim={obs_dim}, action_dim={action_dim}, num_agents={num_agents}, train={args.train_world_model}")
        print(f"   Buffer size: {getattr(args, 'world_model_buffer_size', 10000)}, Use PER: {getattr(args, 'world_model_use_per', True)}")
        print(f"   Batch size: {getattr(args, 'world_model_batch_size', 32)}, Update freq: {getattr(args, 'world_model_update_freq', 1)}")
    
    def save_world_model(self, filepath: str):
        """Save world model checkpoint."""
        if self.world_model_adapter is not None:
            self.world_model_adapter.save_world_model(filepath)
    
    def load_world_model(self, filepath: str):
        """Load world model checkpoint."""
        if self.world_model_adapter is not None:
            self.world_model_adapter.load_world_model(filepath)
    
    def get_world_model_prediction(self, states, actions):
        """Get world model predictions."""
        if self.world_model_adapter is not None:
            return self.world_model_adapter.get_world_model_prediction(states, actions)
        return {}
    
    def rollout_world_model(self, initial_state, actions):
        """Perform world model rollout."""
        if self.world_model_adapter is not None:
            return self.world_model_adapter.rollout_world_model(initial_state, actions)
        return {}
