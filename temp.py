        best_actions = np.zeros((n_envs, n_agents, action_dim))
        updated_hidden_states = world_model_hidden_states.clone()

        for env_idx in range(n_envs):
            env_obs = obs[env_idx]  # [n_agents, obs_dim]
            env_candidates = action_candidates[env_idx]  # [n_agents, n_candidates, action_dim]
            env_rnn_critic = rnn_states_critic[env_idx]  # [n_agents, recurrent_N, hidden_size]
            env_masks = masks[env_idx]  # [n_agents, 1]
            env_hidden_state = world_model_hidden_states[env_idx]  # [num_layers, 1, hidden_dim]
            
            # Generate all joint action combinations
            joint_actions = []
            for combination in itertools.product(*[range(n_candidates) for _ in range(n_agents)]):
                joint_action = np.array([env_candidates[agent_idx, cand_idx] 
                                       for agent_idx, cand_idx in enumerate(combination)])
                joint_actions.append(joint_action)
            
            joint_actions = np.array(joint_actions)  # [n_combinations, n_agents, action_dim]
            
            # Evaluate each combination with world model (with memory)
            best_score = float('-inf')
            best_combination_idx = 0
            best_hidden_state = env_hidden_state.clone()
            
            for comb_idx, joint_action in enumerate(joint_actions):
                score, new_hidden_state = self._evaluate_joint_action_with_world_model_memory(
                    env_obs, joint_action, env_rnn_critic, env_masks, env_hidden_state
                )
                
                if score > best_score:
                    best_score = score
                    best_combination_idx = comb_idx
                    best_hidden_state = new_hidden_state
            
            best_actions[env_idx] = joint_actions[best_combination_idx]
            updated_hidden_states[env_idx] = best_hidden_state
        
        return best_actions, updated_hidden_states