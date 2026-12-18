from XPolicyLab.utils.action_chunks import validate_action_chunk


def eval_one_episode(task_env, model_client):
    model_client.call(func_name="reset")
    while not task_env.is_episode_end():
        model_client.call(func_name="update_obs", obs=task_env.get_obs())
        actions = model_client.call(func_name="get_action")
        validate_action_chunk(actions, task_env)
        for index, action in enumerate(actions):
            task_env.take_action(action)
            if task_env.is_episode_end() or index + 1 == len(actions):
                break
            model_client.call(func_name="update_obs", obs=task_env.get_obs())
