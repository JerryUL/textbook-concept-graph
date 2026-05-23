import os


MODEL_URLS = {
    "qwen": "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
    "doubao": "https://ark.cn-beijing.volces.com/api/v3/chat/completions",
}

MODEL_API_KEY_ENVS = {
    "qwen": ("DASHSCOPE_API_KEY",),
    "doubao": ("DOUBAO_API_KEY",),
}

MODEL_KEYWORDS = (
    ("doubao", "doubao"),
    ("qwen", "qwen"),
)


def _get_first_env(var_names):
    for var_name in var_names:
        value = os.environ.get(var_name, "").strip()
        if value:
            return value
    return ""


def _infer_provider(model):
    model_text = str(model or "").lower()
    for keyword, provider in MODEL_KEYWORDS:
        if keyword in model_text:
            return provider
    raise ValueError(
        f"无法根据模型名推断服务提供方: {model}. "
    )


def get_model_info(model):
    provider = _infer_provider(model)
    api_key = _get_first_env(MODEL_API_KEY_ENVS[provider])
    if not api_key:
        env_names = ", ".join(MODEL_API_KEY_ENVS[provider])
        raise ValueError(f"{provider} 模型缺少 API Key，请设置环境变量: {env_names}")
    return MODEL_URLS[provider], api_key


def get_embedding_api_key():
    api_key = _get_first_env(MODEL_API_KEY_ENVS["qwen"])
    if not api_key:
        env_names = ", ".join(MODEL_API_KEY_ENVS["qwen"])
        raise ValueError(f"Embedding 缺少 API Key，请设置环境变量: {env_names}")
    return api_key
